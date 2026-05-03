#!/usr/bin/env python3
"""
V2 — Street / billboard counter: YOLO multi-class + ByteTrack + LineZone.
Optimized for timelapse: no smoothing lag, resolution-aware stationary filter,
unique-ID tracking, and rich stats in a text-only report.
"""
from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def parse_class_colors_bgra(cfg: dict) -> dict[int, tuple[int, int, int, int]]:
    raw = cfg.get("class_colors_bgr") or {}
    out: dict[int, tuple[int, int, int, int]] = {}
    for k, v in raw.items():
        cid = int(k)
        t = tuple(int(x) for x in v)
        if len(t) == 3:
            out[cid] = (t[0], t[1], t[2], 255)
        else:
            out[cid] = (t[0], t[1], t[2], t[3])
    return out


def build_class_palette(class_ids, bgra_by_class):
    import supervision as sv

    mc = max(class_ids)
    colors = []
    fallback = sv.Color(r=160, g=160, b=160)
    for i in range(mc + 1):
        if i in bgra_by_class:
            b, g, r, _a = bgra_by_class[i]
            colors.append(sv.Color(r=r, g=g, b=b))
        else:
            colors.append(fallback)
    return sv.ColorPalette(colors)


class StationaryTrackFilter:
    """
    Resolution-aware stationary filter.
    Displacement threshold is expressed as a fraction of the frame diagonal,
    so it works correctly at any resolution (1080p, 4K, etc.).
    """

    def __init__(
        self,
        class_ids: set[int],
        min_frames_observed: int,
        max_displacement_frac: float,
        frame_width: int,
        frame_height: int,
        prune_absent_frames: int = 300,
    ) -> None:
        self.class_ids = class_ids
        self.min_frames_observed = min_frames_observed
        self.max_center_displacement_px = max_displacement_frac * math.hypot(
            frame_width, frame_height
        )
        self.prune_absent_frames = prune_absent_frames
        self._first_center: dict[int, tuple[float, float]] = {}
        self._max_disp: dict[int, float] = {}
        self._age_frames: dict[int, int] = {}
        self._last_seen: dict[int, int] = {}

    def apply(self, detections, frame_idx: int):
        if len(detections) == 0:
            self._prune_stale(frame_idx, set())
            return detections
        if detections.tracker_id is None or detections.class_id is None:
            return detections

        tids_in_frame: set[int] = set()
        for i in range(len(detections)):
            tid = int(detections.tracker_id[i])
            cid = int(detections.class_id[i])
            tids_in_frame.add(tid)
            self._last_seen[tid] = frame_idx
            if cid not in self.class_ids:
                continue
            x1, y1, x2, y2 = detections.xyxy[i]
            cx = (float(x1) + float(x2)) * 0.5
            cy = (float(y1) + float(y2)) * 0.5
            if tid not in self._first_center:
                self._first_center[tid] = (cx, cy)
                self._max_disp[tid] = 0.0
                self._age_frames[tid] = 0
            fx, fy = self._first_center[tid]
            d = float(np.hypot(cx - fx, cy - fy))
            self._max_disp[tid] = max(self._max_disp[tid], d)
            self._age_frames[tid] += 1

        keep = np.ones(len(detections), dtype=bool)
        for i in range(len(detections)):
            tid = int(detections.tracker_id[i])
            cid = int(detections.class_id[i])
            if cid not in self.class_ids:
                continue
            if self._age_frames.get(tid, 0) < self.min_frames_observed:
                continue
            if self._max_disp.get(tid, 0.0) < self.max_center_displacement_px:
                keep[i] = False

        self._prune_stale(frame_idx, tids_in_frame)
        return detections[keep]

    def _prune_stale(self, frame_idx: int, tids_in_frame: set[int]) -> None:
        for tid in list(self._first_center.keys()):
            if tid in tids_in_frame:
                continue
            if frame_idx - self._last_seen.get(tid, 0) > self.prune_absent_frames:
                self._first_center.pop(tid, None)
                self._max_disp.pop(tid, None)
                self._age_frames.pop(tid, None)
                self._last_seen.pop(tid, None)


class RunStats:
    """Accumulates per-frame stats for the final report."""

    def __init__(self, class_ids: list[int]) -> None:
        self.class_ids = class_ids
        self.unique_ids_by_class: dict[int, set[int]] = defaultdict(set)
        self.frame_counts_by_class: dict[int, list[int]] = {c: [] for c in class_ids}
        self.peak_simultaneous_by_class: dict[int, int] = {c: 0 for c in class_ids}
        self.peak_simultaneous_frame: dict[int, int] = {c: 0 for c in class_ids}
        self.total_frames = 0
        self.first_detection_frame: dict[int, int | None] = {c: None for c in class_ids}
        self.last_detection_frame: dict[int, int | None] = {c: None for c in class_ids}

    def update(self, detections, frame_idx: int) -> None:
        self.total_frames = frame_idx + 1
        counts: dict[int, int] = {c: 0 for c in self.class_ids}
        if detections.tracker_id is not None and detections.class_id is not None:
            for i in range(len(detections)):
                tid = int(detections.tracker_id[i])
                cid = int(detections.class_id[i])
                if cid in counts:
                    counts[cid] += 1
                    self.unique_ids_by_class[cid].add(tid)
                    if self.first_detection_frame[cid] is None:
                        self.first_detection_frame[cid] = frame_idx
                    self.last_detection_frame[cid] = frame_idx
        for c in self.class_ids:
            self.frame_counts_by_class[c].append(counts[c])
            if counts[c] > self.peak_simultaneous_by_class[c]:
                self.peak_simultaneous_by_class[c] = counts[c]
                self.peak_simultaneous_frame[c] = frame_idx


def class_name_for_id(names: dict[int, str], class_id: int) -> str:
    v = names.get(class_id)
    if v is None:
        v = names.get(str(class_id))
    return str(v if v is not None else f"class_{class_id}")


def fmt_timestamp(frame: int, fps: float) -> str:
    secs = frame / fps if fps > 0 else 0
    m, s = divmod(int(secs), 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_report(
    run_dir: Path,
    video_path: Path,
    frame_idx: int,
    fps: float,
    resolution: tuple[int, int],
    classes_tracked: list[int],
    line_zone,
    model_names: dict,
    outputs_block: dict,
    stats: RunStats,
) -> Path:
    iso_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    duration = fmt_timestamp(frame_idx, fps)
    in_pc = {int(k): int(v) for k, v in line_zone.in_count_per_class.items()}
    out_pc = {int(k): int(v) for k, v in line_zone.out_count_per_class.items()}
    all_cids = sorted(set(classes_tracked) | set(in_pc.keys()) | set(out_pc.keys()))

    lines: list[str] = [
        "STREET / BILLBOARD — FINAL REPORT (V2)",
        "=" * 52,
        f"Generated:     {iso_now}",
        f"Source video:   {video_path.name}",
        f"Frames:         {frame_idx}",
        f"Duration:       {duration}",
        f"FPS:            {fps:.3f}",
        f"Resolution:     {resolution[0]} x {resolution[1]}",
        "",
        "",
        "TOTAL UNIQUE DETECTIONS",
        "-" * 52,
    ]
    total_unique_all = 0
    for cid in all_cids:
        name = class_name_for_id(model_names, int(cid))
        n = len(stats.unique_ids_by_class.get(cid, set()))
        total_unique_all += n
        lines.append(f"  {name:<16}  {n} unique")
    lines.append(f"  {'ALL':<16}  {total_unique_all} unique")

    lines.extend([
        "",
        "",
        "PEAK SIMULTANEOUS (most on screen at once)",
        "-" * 52,
    ])
    for cid in all_cids:
        name = class_name_for_id(model_names, int(cid))
        peak = stats.peak_simultaneous_by_class.get(cid, 0)
        peak_f = stats.peak_simultaneous_frame.get(cid, 0)
        ts = fmt_timestamp(peak_f, fps)
        lines.append(f"  {name:<16}  {peak} (frame {peak_f}, ~{ts})")

    lines.extend([
        "",
        "",
        "AVERAGE DETECTIONS PER FRAME",
        "-" * 52,
    ])
    for cid in all_cids:
        name = class_name_for_id(model_names, int(cid))
        counts = stats.frame_counts_by_class.get(cid, [])
        avg = sum(counts) / max(len(counts), 1)
        lines.append(f"  {name:<16}  {avg:.1f}")

    lines.extend([
        "",
        "",
        "FIRST / LAST DETECTION",
        "-" * 52,
    ])
    for cid in all_cids:
        name = class_name_for_id(model_names, int(cid))
        ff = stats.first_detection_frame.get(cid)
        lf = stats.last_detection_frame.get(cid)
        first_s = f"frame {ff} (~{fmt_timestamp(ff, fps)})" if ff is not None else "none"
        last_s = f"frame {lf} (~{fmt_timestamp(lf, fps)})" if lf is not None else "none"
        lines.append(f"  {name:<16}  first: {first_s}")
        lines.append(f"  {'':<16}  last:  {last_s}")

    lines.extend([
        "",
        "",
        "LINE CROSSINGS",
        "-" * 52,
        f"  Inbound:      {line_zone.in_count}",
        f"  Outbound:     {line_zone.out_count}",
        f"  Total:        {line_zone.in_count + line_zone.out_count}",
        "",
    ])
    for cid in all_cids:
        name = class_name_for_id(model_names, int(cid))
        inc = int(in_pc.get(cid, 0))
        outc = int(out_pc.get(cid, 0))
        lines.append(
            f"  [{cid:>2}] {name:<16}  in: {inc:<5}  out: {outc:<5}  total: {inc + outc}"
        )

    lines.extend([
        "",
        "",
        "OUTPUT FILES",
        "-" * 52,
    ])
    for k, v in outputs_block.items():
        if v:
            lines.append(f"  {k}: {v}")

    lines.extend([
        "",
        "Note: Inbound vs outbound follows LineZone geometry.",
        "Adjust line.start / line.end in config to swap for your shot.",
    ])

    report_path = run_dir / "final_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def bgra_put_text(
    bgra: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int, int],
    size: int = 18,
) -> None:
    b, g, r, a = color
    rgb = (r, g, b)
    pil = Image.fromarray(cv2.cvtColor(bgra, cv2.COLOR_BGRA2RGBA))
    draw = ImageDraw.Draw(pil, "RGBA")
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        font = ImageFont.load_default()
    draw.text(org, text, fill=(*rgb, a), font=font)
    out = np.array(pil)
    bgra[:, :, :] = cv2.cvtColor(out, cv2.COLOR_RGBA2BGRA)


def composite_bgra_over_bgr(frame_bgr: np.ndarray, overlay_bgra: np.ndarray) -> np.ndarray:
    a = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = overlay_bgra[:, :, :3].astype(np.float32)
    bg = frame_bgr.astype(np.float32)
    out = bg * (1.0 - a) + fg * a
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_detections_bgra(
    bgra, xyxy, tracker_ids, class_ids, colors_by_class, default_bgra, thickness, id_font_size
):
    if xyxy is None or len(xyxy) == 0:
        return
    for i, box in enumerate(xyxy):
        x1, y1, x2, y2 = map(int, box)
        cid = int(class_ids[i]) if class_ids is not None and len(class_ids) > i else -1
        box_color = colors_by_class.get(cid, default_bgra)
        cv2.rectangle(bgra, (x1, y1), (x2, y2), box_color, thickness, lineType=cv2.LINE_AA)
        if tracker_ids is not None and len(tracker_ids) > i:
            tid = int(tracker_ids[i])
            bgra_put_text(bgra, f"#{tid}", (x1, max(0, y1 - 3)), box_color, size=id_font_size)


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 counter — optimized for timelapse.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "v2.yaml")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args()

    cfg_path = args.config if args.config.is_absolute() else resolve_path(args.config)
    cfg = load_config(cfg_path)

    import supervision as sv
    from ultralytics import YOLO

    video_path = resolve_path(cfg["video"])
    if not video_path.is_file():
        print(f"Video not found: {video_path}", file=sys.stderr)
        return 1

    out_root = resolve_path(cfg["output_dir"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = out_root / run_id
    preview_dir = run_dir / "preview"
    alpha_dir = run_dir / "alpha_png"
    composite_dir = run_dir / "composite_on_video"
    preview_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("export_alpha_png", True):
        alpha_dir.mkdir(parents=True, exist_ok=True)
    if cfg.get("export_composite_on_video", True):
        composite_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}", file=sys.stderr)
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    ls = cfg["line"]["start"]
    le = cfg["line"]["end"]
    start = sv.Point(int(ls[0] * width), int(ls[1] * height))
    end = sv.Point(int(le[0] * width), int(le[1] * height))

    min_cross = int(cfg.get("minimum_crossing_threshold", 2))
    line_zone = sv.LineZone(start=start, end=end, minimum_crossing_threshold=min_cross)

    # ByteTrack — tuned for timelapse (shorter buffer, faster activation)
    tr = cfg.get("tracking") or {}
    track_fps = max(1, int(round(fps)))
    tracker = sv.ByteTrack(
        track_activation_threshold=float(tr.get("track_activation_threshold", 0.25)),
        lost_track_buffer=int(tr.get("lost_track_buffer", 30)),
        minimum_matching_threshold=float(tr.get("minimum_matching_threshold", 0.7)),
        frame_rate=track_fps,
        minimum_consecutive_frames=int(tr.get("minimum_consecutive_frames", 1)),
    )

    # Resolution-aware stationary filter
    st = cfg.get("stationary_filter") or {}
    stationary_filter: StationaryTrackFilter | None = None
    if st.get("enabled", False):
        stationary_filter = StationaryTrackFilter(
            class_ids=set(int(x) for x in st.get("class_ids", [2])),
            min_frames_observed=int(st.get("min_frames_observed", 20)),
            max_displacement_frac=float(st.get("max_displacement_frac", 0.012)),
            frame_width=width,
            frame_height=height,
            prune_absent_frames=int(st.get("prune_absent_frames", 200)),
        )

    # Smoothing — disabled by default for timelapse (causes box lag)
    sm = cfg.get("smoothing") or {}
    smoother = None
    if sm.get("enabled", False):
        smoother = sv.DetectionsSmoother(length=int(sm.get("window_length", 3)))

    model_name = cfg["model"]
    candidates = [
        PROJECT_ROOT / "deps" / "models" / model_name,
        Path(model_name),
    ]
    local_weights = next((p for p in candidates if p.is_file()), None)
    device = cfg.get("device")
    model = YOLO(str(local_weights) if local_weights is not None else model_name)
    model_names: dict[int, str] = {int(k): str(v) for k, v in model.names.items()}
    classes = [int(c) for c in cfg.get("classes", [0])]
    bgra_by_class = parse_class_colors_bgra(cfg)
    class_palette = build_class_palette(classes, bgra_by_class)
    conf = float(cfg["conf"])
    iou = float(cfg["iou"])
    inf = cfg.get("inference") or {}
    predict_kw: dict = {"conf": conf, "iou": iou, "classes": classes, "verbose": False}
    if device is not None:
        predict_kw["device"] = device
    if inf.get("imgsz") is not None:
        predict_kw["imgsz"] = int(inf["imgsz"])
    if inf.get("max_det") is not None:
        predict_kw["max_det"] = int(inf["max_det"])

    alpha_cfg = cfg["alpha"]
    box_color = tuple(int(x) for x in alpha_cfg["box_color"])
    line_color = tuple(int(x) for x in alpha_cfg["line_color"])
    text_color = tuple(int(x) for x in alpha_cfg["text_color"])
    box_thickness = int(alpha_cfg.get("box_thickness", 1))
    line_thickness = int(alpha_cfg.get("line_thickness", 2))
    id_font_size = int(alpha_cfg.get("id_label_font_size", 12))

    preview_cfg = cfg.get("preview") or {}
    pv_thick = int(preview_cfg.get("box_thickness", 1))
    box_annotator = sv.BoxAnnotator(
        color=class_palette, thickness=pv_thick, color_lookup=sv.ColorLookup.CLASS
    )
    label_annotator = sv.LabelAnnotator(
        color=class_palette,
        text_color=sv.Color.WHITE,
        text_scale=float(preview_cfg.get("label_text_scale", 0.32)),
        text_thickness=int(preview_cfg.get("label_text_thickness", 1)),
        text_padding=int(preview_cfg.get("label_text_padding", 4)),
        color_lookup=sv.ColorLookup.CLASS,
    )

    preview_scale = cfg.get("preview_scale")
    pw, ph = width, height
    if preview_scale is not None and float(preview_scale) != 1.0:
        s = float(preview_scale)
        pw = max(1, int(width * s))
        ph = max(1, int(height * s))

    writer = None
    if cfg.get("export_preview_video", True):
        fourcc = cv2.VideoWriter_fourcc(*str(cfg.get("preview_codec", "mp4v")))
        writer = cv2.VideoWriter(str(preview_dir / "preview_tracking.mp4"), fourcc, fps, (pw, ph))

    composite_writer = None
    if cfg.get("export_composite_on_video", True):
        cc = cv2.VideoWriter_fourcc(*str(cfg.get("composite_codec", "mp4v")))
        composite_writer = cv2.VideoWriter(
            str(composite_dir / "render_on_source.mp4"), cc, fps, (width, height)
        )

    bar_total = args.max_frames if args.max_frames is not None else (frame_count or None)
    stats = RunStats(classes)

    frame_idx = 0
    pbar = tqdm(total=bar_total, unit="frame", desc="Rendering", dynamic_ncols=True, mininterval=0.2)
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(source=frame, **predict_kw)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = tracker.update_with_detections(detections)
        if stationary_filter is not None:
            detections = stationary_filter.apply(detections, frame_idx)
        if smoother is not None:
            detections = smoother.update_with_detections(detections)

        stats.update(detections, frame_idx)
        line_zone.trigger(detections)

        # Preview
        preview = frame.copy()
        preview = box_annotator.annotate(scene=preview, detections=detections)
        if detections.tracker_id is not None and len(detections.tracker_id):
            labels = [f"#{int(tid)}" for tid in detections.tracker_id]
            preview = label_annotator.annotate(scene=preview, detections=detections, labels=labels)
        elif len(detections):
            preview = label_annotator.annotate(scene=preview, detections=detections)
        if cfg.get("show_counting_line", False):
            cv2.line(
                preview,
                (start.x, start.y), (end.x, end.y),
                (int(box_color[0]), int(box_color[1]), int(box_color[2])),
                line_thickness, cv2.LINE_AA,
            )
        if preview_cfg.get("show_status_bar", False):
            total = line_zone.in_count + line_zone.out_count
            status = f"crossings: {total}"
            cv2.putText(preview, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (40, 40, 40), 4, cv2.LINE_AA)
            cv2.putText(preview, status, (16, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (240, 240, 240), 2, cv2.LINE_AA)
        if preview_scale is not None and float(preview_scale) != 1.0:
            preview = cv2.resize(preview, (pw, ph), interpolation=cv2.INTER_AREA)
        if writer is not None:
            writer.write(preview)

        # Alpha / composite overlay
        need_overlay = cfg.get("export_alpha_png", True) or cfg.get("export_composite_on_video", True)
        if need_overlay:
            bgra = np.zeros((height, width, 4), dtype=np.uint8)
            if cfg.get("show_counting_line", False):
                cv2.line(bgra, (start.x, start.y), (end.x, end.y), line_color, line_thickness, cv2.LINE_AA)
            draw_detections_bgra(
                bgra, detections.xyxy, detections.tracker_id, detections.class_id,
                bgra_by_class, box_color, box_thickness, id_font_size,
            )
            if alpha_cfg.get("show_crossings_total", False):
                total = line_zone.in_count + line_zone.out_count
                bgra_put_text(bgra, f"crossings: {total}", (16, 28), text_color, size=18)
            if cfg.get("export_alpha_png", True):
                cv2.imwrite(str(alpha_dir / f"frame_{frame_idx:06d}.png"), bgra)
            if composite_writer is not None:
                composite_writer.write(composite_bgra_over_bgr(frame, bgra))

        frame_idx += 1
        pbar.update(1)
        if detections.class_id is not None and len(detections):
            bits = []
            for c in classes:
                n = int(np.sum(detections.class_id == c))
                if n:
                    bits.append(f"{class_name_for_id(model_names, c)[:4]}:{n}")
            det_s = " ".join(bits) if bits else "det=0"
        else:
            det_s = f"det={len(detections)}"
        uniq_people = len(stats.unique_ids_by_class.get(0, set()))
        pbar.set_postfix_str(
            f"in={line_zone.in_count} out={line_zone.out_count} {det_s} uniq_ppl={uniq_people}",
            refresh=False,
        )
        if args.max_frames is not None and frame_idx >= args.max_frames:
            break

    pbar.close()
    cap.release()
    if writer is not None:
        writer.release()
    if composite_writer is not None:
        composite_writer.release()

    outputs_block = {
        "preview_video": str(preview_dir / "preview_tracking.mp4") if writer else None,
        "composite_on_source_video": str(composite_dir / "render_on_source.mp4") if composite_writer else None,
        "alpha_png_dir": str(alpha_dir) if cfg.get("export_alpha_png", True) else None,
    }

    if cfg.get("export_final_report", True):
        rp = write_report(
            run_dir, video_path, frame_idx, fps, (width, height),
            classes, line_zone, model_names, outputs_block, stats,
        )
        outputs_block["final_report"] = str(rp)

    # Print summary to console
    print()
    print(f"Processed {frame_idx} frames from {video_path.name}")
    print(f"Run output: {run_dir}")
    for cid in classes:
        name = class_name_for_id(model_names, cid)
        n = len(stats.unique_ids_by_class.get(cid, set()))
        peak = stats.peak_simultaneous_by_class.get(cid, 0)
        print(f"  {name}: {n} unique detected, peak {peak} at once")
    print(f"  Line crossings: in={line_zone.in_count} out={line_zone.out_count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
