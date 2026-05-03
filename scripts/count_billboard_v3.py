#!/usr/bin/env python3
"""
V3 — Street / billboard counter. Alpha PNG + report only.
YOLO multi-class + ByteTrack. Lean render path for long 4K runs.
Labels: P  N for people, V  N for vehicles.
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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CLASS_PREFIX = {0: "P", 2: "V"}


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(p: str | Path) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_class_colors_bgra(cfg: dict) -> dict[int, tuple[int, int, int, int]]:
    raw = cfg.get("class_colors_bgr") or {}
    out: dict[int, tuple[int, int, int, int]] = {}
    for k, v in raw.items():
        cid = int(k)
        t = tuple(int(x) for x in v)
        out[cid] = (t[0], t[1], t[2], t[3]) if len(t) == 4 else (t[0], t[1], t[2], 255)
    return out


def make_label(class_id: int, tracker_id: int) -> str:
    prefix = CLASS_PREFIX.get(class_id, "?")
    return f"{prefix}  {tracker_id}"


class StationaryTrackFilter:
    def __init__(self, class_ids, min_frames_observed, max_displacement_frac,
                 frame_width, frame_height, prune_absent_frames=200):
        self.class_ids = set(class_ids)
        self.min_frames = min_frames_observed
        self.max_disp_px = max_displacement_frac * math.hypot(frame_width, frame_height)
        self.prune_after = prune_absent_frames
        self._first: dict[int, tuple[float, float]] = {}
        self._max_d: dict[int, float] = {}
        self._age: dict[int, int] = {}
        self._seen: dict[int, int] = {}

    def apply(self, detections, frame_idx):
        if len(detections) == 0:
            self._prune(frame_idx, set())
            return detections
        if detections.tracker_id is None or detections.class_id is None:
            return detections
        tids: set[int] = set()
        for i in range(len(detections)):
            tid, cid = int(detections.tracker_id[i]), int(detections.class_id[i])
            tids.add(tid)
            self._seen[tid] = frame_idx
            if cid not in self.class_ids:
                continue
            x1, y1, x2, y2 = detections.xyxy[i]
            cx, cy = (float(x1) + float(x2)) * 0.5, (float(y1) + float(y2)) * 0.5
            if tid not in self._first:
                self._first[tid] = (cx, cy)
                self._max_d[tid] = 0.0
                self._age[tid] = 0
            fx, fy = self._first[tid]
            self._max_d[tid] = max(self._max_d[tid], float(np.hypot(cx - fx, cy - fy)))
            self._age[tid] += 1
        keep = np.ones(len(detections), dtype=bool)
        for i in range(len(detections)):
            tid, cid = int(detections.tracker_id[i]), int(detections.class_id[i])
            if cid in self.class_ids and self._age.get(tid, 0) >= self.min_frames:
                if self._max_d.get(tid, 0.0) < self.max_disp_px:
                    keep[i] = False
        self._prune(frame_idx, tids)
        return detections[keep]

    def _prune(self, frame_idx, alive):
        for tid in list(self._first):
            if tid not in alive and frame_idx - self._seen.get(tid, 0) > self.prune_after:
                for d in (self._first, self._max_d, self._age, self._seen):
                    d.pop(tid, None)


class RunStats:
    def __init__(self, class_ids):
        self.class_ids = class_ids
        self.unique_ids: dict[int, set[int]] = defaultdict(set)
        self.frame_counts: dict[int, list[int]] = {c: [] for c in class_ids}
        self.peak: dict[int, int] = {c: 0 for c in class_ids}
        self.peak_frame: dict[int, int] = {c: 0 for c in class_ids}
        self.total_frames = 0
        self.first_frame: dict[int, int | None] = {c: None for c in class_ids}
        self.last_frame: dict[int, int | None] = {c: None for c in class_ids}
        # Track lifetime data: (class_id, track_id) → [first_seen, last_seen, frame_count]
        self._track_life: dict[tuple[int, int], list[int]] = {}

    def update(self, detections, frame_idx):
        self.total_frames = frame_idx + 1
        counts = {c: 0 for c in self.class_ids}
        if detections.tracker_id is not None and detections.class_id is not None:
            for i in range(len(detections)):
                tid, cid = int(detections.tracker_id[i]), int(detections.class_id[i])
                if cid in counts:
                    counts[cid] += 1
                    self.unique_ids[cid].add(tid)
                    if self.first_frame[cid] is None:
                        self.first_frame[cid] = frame_idx
                    self.last_frame[cid] = frame_idx
                    # Track lifetime
                    key = (cid, tid)
                    if key not in self._track_life:
                        self._track_life[key] = [frame_idx, frame_idx, 0]
                    self._track_life[key][1] = frame_idx
                    self._track_life[key][2] += 1
        for c in self.class_ids:
            self.frame_counts[c].append(counts[c])
            if counts[c] > self.peak[c]:
                self.peak[c] = counts[c]
                self.peak_frame[c] = frame_idx

    def get_track_lifetimes(self, class_id: int) -> list[int]:
        """Return list of track lifetimes (frame count) for a given class."""
        return [v[2] for (cid, _), v in self._track_life.items() if cid == class_id]

    def estimate_unique(self, class_id: int) -> dict:
        """
        Estimate true unique count using occupancy-based method.

        total_person_frames = avg_per_frame × total_frames (reliable)
        estimated_transit = 80th percentile of track lifetimes (best guess
                            for how long a real person stays in frame —
                            top tracks are least fragmented)
        estimated_unique = total_person_frames / estimated_transit
        """
        lifetimes = self.get_track_lifetimes(class_id)
        if not lifetimes or self.total_frames == 0:
            return {"estimated_unique": 0, "method": "no data"}

        fc = self.frame_counts.get(class_id, [])
        total_obj_frames = sum(fc)
        avg_per_frame = total_obj_frames / max(self.total_frames, 1)

        lifetimes_sorted = sorted(lifetimes)
        n = len(lifetimes_sorted)

        # Percentiles
        p50 = lifetimes_sorted[int(n * 0.50)]
        p75 = lifetimes_sorted[int(n * 0.75)]
        p80 = lifetimes_sorted[min(int(n * 0.80), n - 1)]
        p90 = lifetimes_sorted[min(int(n * 0.90), n - 1)]

        # Use 80th percentile as transit estimate — these are the tracks
        # that survived longest and are most likely complete transits
        transit_est = max(p80, 1)
        estimated = total_obj_frames / transit_est

        # Also compute a range using p75 and p90
        est_low = total_obj_frames / max(p90, 1)
        est_high = total_obj_frames / max(p75, 1)

        return {
            "raw_unique_ids": len(self.unique_ids.get(class_id, set())),
            "total_object_frames": total_obj_frames,
            "avg_per_frame": round(avg_per_frame, 1),
            "track_lifetime_median": p50,
            "track_lifetime_p75": p75,
            "track_lifetime_p80": p80,
            "track_lifetime_p90": p90,
            "transit_estimate_frames": transit_est,
            "estimated_unique": int(round(estimated)),
            "estimated_range_low": int(round(est_low)),
            "estimated_range_high": int(round(est_high)),
        }


def class_name_for_id(names, cid):
    v = names.get(cid) or names.get(str(cid))
    return str(v if v is not None else f"class_{cid}")


def fmt_ts(frame, fps):
    s = int(frame / fps) if fps > 0 else 0
    m, s = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def write_report(run_dir, video_path, frame_idx, fps, resolution,
                 classes_tracked, model_names, outputs_block, stats):
    iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    cids = sorted(set(classes_tracked))
    L = [
        "STREET / BILLBOARD — FINAL REPORT (V3)",
        "=" * 52,
        f"Generated:      {iso}",
        f"Source video:    {video_path.name}",
        f"Frames:          {frame_idx}",
        f"Duration:        {fmt_ts(frame_idx, fps)}",
        f"FPS:             {fps:.3f}",
        f"Resolution:      {resolution[0]} x {resolution[1]}",
    ]

    # Estimated unique counts (occupancy-based)
    L += ["", "", "ESTIMATED UNIQUE COUNT", "-" * 52]
    est_total = 0
    for c in cids:
        nm = class_name_for_id(model_names, c)
        est = stats.estimate_unique(c)
        e = est["estimated_unique"]
        lo = est["estimated_range_low"]
        hi = est["estimated_range_high"]
        est_total += e
        L.append(f"  {nm:<16}  ~{e}  (range: {lo} – {hi})")
    L.append(f"  {'ALL':<16}  ~{est_total}")
    L.append("")
    L.append("  Method: occupancy-based estimation")
    L.append("  total_object_frames / 80th-percentile track lifetime")
    L.append("  Range uses 90th (low) and 75th (high) percentile")

    # Raw tracker IDs (for reference)
    L += ["", "", "RAW TRACKER IDs (inflated — for reference only)", "-" * 52]
    raw_total = 0
    for c in cids:
        n = len(stats.unique_ids.get(c, set()))
        raw_total += n
        L.append(f"  {class_name_for_id(model_names, c):<16}  {n} IDs")
    L.append(f"  {'ALL':<16}  {raw_total} IDs")

    # Track lifetime analysis
    L += ["", "", "TRACK LIFETIME ANALYSIS (frames)", "-" * 52]
    for c in cids:
        nm = class_name_for_id(model_names, c)
        est = stats.estimate_unique(c)
        lt = stats.get_track_lifetimes(c)
        if lt:
            L.append(f"  {nm}:")
            L.append(f"    median:   {est['track_lifetime_median']} frames ({est['track_lifetime_median']/fps:.1f}s)")
            L.append(f"    75th pct: {est['track_lifetime_p75']} frames ({est['track_lifetime_p75']/fps:.1f}s)")
            L.append(f"    80th pct: {est['track_lifetime_p80']} frames ({est['track_lifetime_p80']/fps:.1f}s)")
            L.append(f"    90th pct: {est['track_lifetime_p90']} frames ({est['track_lifetime_p90']/fps:.1f}s)")
            L.append(f"    total tracks: {len(lt)}")

    L += ["", "", "PEAK SIMULTANEOUS", "-" * 52]
    for c in cids:
        p, pf = stats.peak.get(c, 0), stats.peak_frame.get(c, 0)
        L.append(f"  {class_name_for_id(model_names, c):<16}  {p} (frame {pf}, ~{fmt_ts(pf, fps)})")
    L += ["", "", "AVERAGE PER FRAME", "-" * 52]
    for c in cids:
        fc = stats.frame_counts.get(c, [])
        L.append(f"  {class_name_for_id(model_names, c):<16}  {sum(fc)/max(len(fc),1):.1f}")
    L += ["", "", "FIRST / LAST DETECTION", "-" * 52]
    for c in cids:
        nm = class_name_for_id(model_names, c)
        ff, lf = stats.first_frame.get(c), stats.last_frame.get(c)
        L.append(f"  {nm:<16}  first: {f'frame {ff} (~{fmt_ts(ff, fps)})' if ff is not None else 'none'}")
        L.append(f"  {'':<16}  last:  {f'frame {lf} (~{fmt_ts(lf, fps)})' if lf is not None else 'none'}")
    L += ["", "", "OUTPUT FILES", "-" * 52]
    for k, v in outputs_block.items():
        if v:
            L.append(f"  {k}: {v}")
    path = run_dir / "final_report.txt"
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def draw_detections_bgra(bgra, xyxy, tracker_ids, class_ids, colors_by_class,
                         default_bgra, thickness, font_scale, font_thickness):
    if xyxy is None or len(xyxy) == 0:
        return
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i, box in enumerate(xyxy):
        x1, y1, x2, y2 = map(int, box)
        cid = int(class_ids[i]) if class_ids is not None and len(class_ids) > i else -1
        c = colors_by_class.get(cid, default_bgra)
        cv2.rectangle(bgra, (x1, y1), (x2, y2), c, thickness, lineType=cv2.LINE_AA)
        if tracker_ids is not None and len(tracker_ids) > i:
            label = make_label(cid, int(tracker_ids[i]))
            ty = max(12, y1 - 6)
            cv2.putText(bgra, label, (x1, ty), font, font_scale, (0, 0, 0, 255),
                        font_thickness + 1, cv2.LINE_AA)
            cv2.putText(bgra, label, (x1, ty), font, font_scale, c,
                        font_thickness, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Main — alpha PNGs + report only, no preview/composite video
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description="V3 production — alpha PNGs + report.")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "config" / "v3.yaml")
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
    alpha_dir = run_dir / "alpha_png"
    alpha_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Could not open video: {video_path}", file=sys.stderr)
        return 1

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # ByteTrack
    tr = cfg.get("tracking") or {}
    tracker = sv.ByteTrack(
        track_activation_threshold=float(tr.get("track_activation_threshold", 0.15)),
        lost_track_buffer=int(tr.get("lost_track_buffer", 75)),
        minimum_matching_threshold=float(tr.get("minimum_matching_threshold", 0.65)),
        frame_rate=max(1, int(round(fps))),
        minimum_consecutive_frames=int(tr.get("minimum_consecutive_frames", 1)),
    )

    # Stationary filter
    st = cfg.get("stationary_filter") or {}
    stationary_filter = None
    if st.get("enabled", False):
        stationary_filter = StationaryTrackFilter(
            class_ids=[int(x) for x in st.get("class_ids", [2])],
            min_frames_observed=int(st.get("min_frames_observed", 20)),
            max_displacement_frac=float(st.get("max_displacement_frac", 0.012)),
            frame_width=width, frame_height=height,
            prune_absent_frames=int(st.get("prune_absent_frames", 200)),
        )

    # YOLO
    model_name = cfg["model"]
    candidates = [PROJECT_ROOT / "deps" / "models" / model_name, Path(model_name)]
    local_weights = next((p for p in candidates if p.is_file()), None)
    model = YOLO(str(local_weights) if local_weights else model_name)
    model_names = {int(k): str(v) for k, v in model.names.items()}
    classes = [int(c) for c in cfg.get("classes", [0])]
    bgra_by_class = parse_class_colors_bgra(cfg)

    predict_kw: dict = {
        "conf": float(cfg["conf"]),
        "iou": float(cfg["iou"]),
        "classes": classes,
        "verbose": False,
    }
    if cfg.get("device") is not None:
        predict_kw["device"] = cfg["device"]
    inf = cfg.get("inference") or {}
    if inf.get("imgsz") is not None:
        predict_kw["imgsz"] = int(inf["imgsz"])
    if inf.get("max_det") is not None:
        predict_kw["max_det"] = int(inf["max_det"])

    # Alpha overlay config
    alpha_cfg = cfg.get("alpha") or {}
    box_color = tuple(int(x) for x in alpha_cfg.get("box_color", [7, 98, 255, 255]))
    box_thickness = int(alpha_cfg.get("box_thickness", 1))
    overlay_font_scale = float(alpha_cfg.get("font_scale", 0.5))
    overlay_font_thick = int(alpha_cfg.get("font_thickness", 1))

    bar_total = args.max_frames if args.max_frames is not None else (frame_count or None)
    stats = RunStats(classes)

    frame_idx = 0
    pbar = tqdm(total=bar_total, unit="frame", desc="Processing", dynamic_ncols=True, mininterval=0.2)

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(source=frame, **predict_kw)[0]
        detections = sv.Detections.from_ultralytics(results)
        detections = tracker.update_with_detections(detections)
        if stationary_filter is not None:
            detections = stationary_filter.apply(detections, frame_idx)

        stats.update(detections, frame_idx)

        # Alpha PNG
        bgra = np.zeros((height, width, 4), dtype=np.uint8)
        draw_detections_bgra(
            bgra, detections.xyxy, detections.tracker_id, detections.class_id,
            bgra_by_class, box_color, box_thickness, overlay_font_scale, overlay_font_thick,
        )
        cv2.imwrite(str(alpha_dir / f"frame_{frame_idx:06d}.png"), bgra)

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
        uniq_p = len(stats.unique_ids.get(0, set()))
        uniq_v = len(stats.unique_ids.get(2, set()))
        pbar.set_postfix_str(f"{det_s} P={uniq_p} V={uniq_v}", refresh=False)

        if args.max_frames is not None and frame_idx >= args.max_frames:
            break

    pbar.close()
    cap.release()

    outputs_block = {"alpha_png_dir": str(alpha_dir)}
    if cfg.get("export_final_report", True):
        rp = write_report(run_dir, video_path, frame_idx, fps, (width, height),
                          classes, model_names, outputs_block, stats)
        outputs_block["final_report"] = str(rp)

    print()
    print(f"Processed {frame_idx} frames from {video_path.name}")
    print(f"Run output: {run_dir}")
    for cid in classes:
        name = class_name_for_id(model_names, cid)
        est = stats.estimate_unique(cid)
        raw = len(stats.unique_ids.get(cid, set()))
        peak = stats.peak.get(cid, 0)
        print(f"  {name}: ~{est['estimated_unique']} estimated unique ({est['estimated_range_low']}–{est['estimated_range_high']}), {raw} raw IDs, peak {peak} simultaneous")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
