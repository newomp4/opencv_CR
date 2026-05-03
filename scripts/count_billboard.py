#!/usr/bin/env python3
"""
Street / billboard counter: YOLO multi-class + ByteTrack + LineZone + optional smoothing.
Writes video outputs, alpha PNGs, summary.json, and a final read-out report (txt + csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# Project root = parent of scripts/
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


def build_class_palette(
    class_ids: list[int], bgra_by_class: dict[int, tuple[int, int, int, int]]
):
    import supervision as sv

    mc = max(class_ids)
    colors: list[sv.Color] = []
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
    Remove detections whose class is in class_ids and whose bbox center stays
    within max_disp of its first-seen position after min_frames_observed frames.
    """

    def __init__(
        self,
        class_ids: set[int],
        min_frames_observed: int,
        max_center_displacement_px: float,
        prune_absent_frames: int = 300,
    ) -> None:
        self.class_ids = class_ids
        self.min_frames_observed = min_frames_observed
        self.max_center_displacement_px = max_center_displacement_px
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
            self._age_frames[tid] = self._age_frames[tid] + 1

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
            last = self._last_seen.get(tid, 0)
            if frame_idx - last > self.prune_absent_frames:
                self._first_center.pop(tid, None)
                self._max_disp.pop(tid, None)
                self._age_frames.pop(tid, None)
                self._last_seen.pop(tid, None)


def class_name_for_id(names: dict[int, str], class_id: int) -> str:
    v = names.get(class_id)
    if v is None:
        v = names.get(str(class_id))
    return str(v if v is not None else f"class_{class_id}")


def write_final_reports(
    run_dir: Path,
    video_path: Path,
    frame_idx: int,
    fps: float,
    resolution: tuple[int, int],
    classes_tracked: list[int],
    line_zone,
    model_names: dict,
    outputs_block: dict,
    cfg: dict,
) -> tuple[Path, Path]:
    """Write human-readable read sheet + CSV with per-class line counts."""
    iso_now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    in_pc = {int(k): int(v) for k, v in line_zone.in_count_per_class.items()}
    out_pc = {int(k): int(v) for k, v in line_zone.out_count_per_class.items()}
    all_cids = sorted(set(classes_tracked) | set(in_pc.keys()) | set(out_pc.keys()))

    lines_txt: list[str] = [
        "STREET / BILLBOARD — FINAL COUNT REPORT",
        "=" * 48,
        f"Generated:     {iso_now}",
        f"Source video:  {video_path}",
        f"Frames:        {frame_idx}",
        f"FPS:           {fps:.3f}",
        f"Resolution:    {resolution[0]} x {resolution[1]}",
        "",
        "LINE CROSSINGS (all classes combined)",
        "-" * 40,
        f"  Inbound:     {line_zone.in_count}",
        f"  Outbound:    {line_zone.out_count}",
        f"  Total:       {line_zone.in_count + line_zone.out_count}",
        "",
        "BY CLASS (COCO ids — inbound / outbound / total)",
        "-" * 40,
    ]

    rows_csv: list[dict[str, str | int]] = []
    for cid in all_cids:
        name = class_name_for_id(model_names, int(cid))
        inc = int(in_pc.get(cid, 0))
        outc = int(out_pc.get(cid, 0))
        tot = inc + outc
        lines_txt.append(f"  [{cid:>2}] {name:<16}  in: {inc:<5}  out: {outc:<5}  total: {tot}")
        rows_csv.append(
            {
                "class_id": cid,
                "class_name": name,
                "line_crossings_inbound": inc,
                "line_crossings_outbound": outc,
                "line_crossings_total": tot,
            }
        )

    lines_txt.extend(
        [
            "",
            "OUTPUT FILES",
            "-" * 40,
        ]
    )
    for k, v in outputs_block.items():
        if v:
            lines_txt.append(f"  {k}: {v}")

    lines_txt.extend(
        [
            "",
            "Note: Inbound vs outbound follows LineZone geometry (line start→end defines sides).",
            "Adjust line.start / line.end in config if these should be swapped for your shot.",
        ]
    )

    report_txt = run_dir / "final_report.txt"
    report_csv = run_dir / "final_report.csv"
    report_txt.write_text("\n".join(lines_txt) + "\n", encoding="utf-8")
    with report_csv.open("w", newline="", encoding="utf-8") as f:
        fields = ["class_id", "class_name", "line_crossings_inbound", "line_crossings_outbound", "line_crossings_total"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_csv)
    return report_txt, report_csv


def bgra_put_text(
    bgra: np.ndarray,
    text: str,
    org: tuple[int, int],
    color: tuple[int, int, int, int],
    size: int = 18,
) -> None:
    """Draw UTF-8-safe text onto a BGRA OpenCV image using Pillow."""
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
    """Straight-alpha composite: overlay BGRA on top of BGR background."""
    a = overlay_bgra[:, :, 3:4].astype(np.float32) / 255.0
    fg = overlay_bgra[:, :, :3].astype(np.float32)
    bg = frame_bgr.astype(np.float32)
    out = bg * (1.0 - a) + fg * a
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_detections_bgra(
    bgra: np.ndarray,
    xyxy: np.ndarray,
    tracker_ids: np.ndarray | None,
    class_ids: np.ndarray | None,
    colors_by_class: dict[int, tuple[int, int, int, int]],
    default_bgra: tuple[int, int, int, int],
    thickness: int,
    id_font_size: int,
) -> None:
    if xyxy is None or len(xyxy) == 0:
        return
    for i, box in enumerate(xyxy):
        x1, y1, x2, y2 = map(int, box)
        cid = int(class_ids[i]) if class_ids is not None and len(class_ids) > i else -1
        box_color = colors_by_class.get(cid, default_bgra)
        cv2.rectangle(bgra, (x1, y1), (x2, y2), box_color, thickness, lineType=cv2.LINE_AA)
        if tracker_ids is not None and len(tracker_ids) > i:
            tid = int(tracker_ids[i])
            label = f"#{tid}"
            bgra_put_text(bgra, label, (x1, max(0, y1 - 3)), box_color, size=id_font_size)


def main() -> int:
    parser = argparse.ArgumentParser(description="Count people crossing a line with YOLO + tracking.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "config" / "default.yaml",
        help="Path to YAML config",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Stop after N frames (for quick tests)",
    )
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
    tr = cfg.get("tracking") or {}
    track_fps = max(1, int(round(fps)))
    tracker = sv.ByteTrack(
        track_activation_threshold=float(tr.get("track_activation_threshold", 0.3)),
        lost_track_buffer=int(tr.get("lost_track_buffer", 90)),
        minimum_matching_threshold=float(tr.get("minimum_matching_threshold", 0.8)),
        frame_rate=track_fps,
        minimum_consecutive_frames=int(tr.get("minimum_consecutive_frames", 2)),
    )

    st = cfg.get("stationary_filter") or {}
    stationary_filter: StationaryTrackFilter | None = None
    if st.get("enabled", False):
        stationary_filter = StationaryTrackFilter(
            class_ids=set(int(x) for x in st.get("class_ids", [2])),
            min_frames_observed=int(st.get("min_frames_observed", 45)),
            max_center_displacement_px=float(st.get("max_center_displacement_px", 22)),
            prune_absent_frames=int(st.get("prune_absent_frames", 300)),
        )

    sm = cfg.get("smoothing") or {}
    smoother: sv.DetectionsSmoother | None = None
    if sm.get("enabled", True):
        smoother = sv.DetectionsSmoother(length=int(sm.get("window_length", 7)))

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
    predict_kw: dict = {
        "conf": conf,
        "iou": iou,
        "classes": classes,
        "verbose": False,
    }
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
        preview_path = preview_dir / "preview_tracking.mp4"
        writer = cv2.VideoWriter(str(preview_path), fourcc, fps, (pw, ph))

    composite_writer = None
    if cfg.get("export_composite_on_video", True):
        cc = cv2.VideoWriter_fourcc(*str(cfg.get("composite_codec", "mp4v")))
        composite_path = composite_dir / "render_on_source.mp4"
        composite_writer = cv2.VideoWriter(str(composite_path), cc, fps, (width, height))

    if args.max_frames is not None:
        bar_total = args.max_frames
    elif frame_count > 0:
        bar_total = frame_count
    else:
        bar_total = None

    frame_idx = 0
    pbar = tqdm(
        total=bar_total,
        unit="frame",
        desc="Rendering",
        dynamic_ncols=True,
        mininterval=0.2,
    )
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
        line_zone.trigger(detections)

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
                (start.x, start.y),
                (end.x, end.y),
                (int(box_color[0]), int(box_color[1]), int(box_color[2])),
                line_thickness,
                cv2.LINE_AA,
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

        need_overlay = cfg.get("export_alpha_png", True) or cfg.get("export_composite_on_video", True)
        if need_overlay:
            bgra = np.zeros((height, width, 4), dtype=np.uint8)
            if cfg.get("show_counting_line", False):
                cv2.line(bgra, (start.x, start.y), (end.x, end.y), line_color, line_thickness, cv2.LINE_AA)
            draw_detections_bgra(
                bgra,
                detections.xyxy,
                detections.tracker_id,
                detections.class_id,
                bgra_by_class,
                box_color,
                box_thickness,
                id_font_size,
            )
            if alpha_cfg.get("show_crossings_total", False):
                total = line_zone.in_count + line_zone.out_count
                bgra_put_text(bgra, f"crossings: {total}", (16, 28), text_color, size=18)
            if cfg.get("export_alpha_png", True):
                out_png = alpha_dir / f"frame_{frame_idx:06d}.png"
                cv2.imwrite(str(out_png), bgra)
            if composite_writer is not None:
                blended = composite_bgra_over_bgr(frame, bgra)
                composite_writer.write(blended)

        frame_idx += 1
        pbar.update(1)
        if detections.class_id is not None and len(detections):
            bits = []
            for c in classes:
                n = int(np.sum(detections.class_id == c))
                if n:
                    short = class_name_for_id(model_names, c)[:4]
                    bits.append(f"{short}:{n}")
            det_s = " ".join(bits) if bits else "det=0"
        else:
            det_s = f"det={len(detections)}"
        pbar.set_postfix_str(
            f"in={line_zone.in_count} out={line_zone.out_count} {det_s}",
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
        "preview_video": str(preview_dir / "preview_tracking.mp4") if writer is not None else None,
        "composite_on_source_video": str(composite_dir / "render_on_source.mp4")
        if composite_writer is not None
        else None,
        "alpha_png_dir": str(alpha_dir) if cfg.get("export_alpha_png", True) else None,
    }

    in_summary = {int(k): int(v) for k, v in line_zone.in_count_per_class.items()}
    out_summary = {int(k): int(v) for k, v in line_zone.out_count_per_class.items()}
    per_class: dict[str, dict[str, int | str]] = {}
    for cid in sorted(set(classes) | set(in_summary.keys()) | set(out_summary.keys())):
        inc = int(in_summary.get(cid, 0))
        outc = int(out_summary.get(cid, 0))
        per_class[str(cid)] = {
            "name": class_name_for_id(model_names, cid),
            "line_in": inc,
            "line_out": outc,
            "line_total": inc + outc,
        }

    report_txt_path: str | None = None
    report_csv_path: str | None = None
    if cfg.get("export_final_report", True):
        rtp, rcp = write_final_reports(
            run_dir,
            video_path,
            frame_idx,
            fps,
            (width, height),
            classes,
            line_zone,
            model_names,
            outputs_block,
            cfg,
        )
        report_txt_path = str(rtp)
        report_csv_path = str(rcp)
        outputs_block["final_report_txt"] = report_txt_path
        outputs_block["final_report_csv"] = report_csv_path

    summary = {
        "video": str(video_path),
        "frames": frame_idx,
        "fps": fps,
        "resolution": [width, height],
        "stationary_filter": (cfg.get("stationary_filter") or {"enabled": False}),
        "classes_tracked": classes,
        "line_in_count": line_zone.in_count,
        "line_out_count": line_zone.out_count,
        "total_crossings": line_zone.in_count + line_zone.out_count,
        "counts_per_class": per_class,
        "run_dir": str(run_dir),
        "outputs": outputs_block,
    }
    summary_path = run_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
