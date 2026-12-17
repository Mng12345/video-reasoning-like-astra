#!/usr/bin/env python3
"""Track pen pose (dark or colored pen) and reconstruct virtual nib paths with a lower anchor.

Why a lower anchor: angular noise in the pen axis is amplified by the distance from the
tracked point to the hidden nib. Tracking a point on the lower barrel / label (closer to
the nib) via optical flow reduces that lever arm. The cap/label centroid is only a fallback.

Example (dark pen, cap mask in ROI, label anchor ROI in full-frame coordinates):
  python pen_pose_track.py video.mp4 --out out --start 0 --end 3.77 \
      --roi 0,640,720,640 --method dark --gray-threshold 45 \
      --anchor-roi 0,1000,220,220 --k 0.4,0.6,0.8

Outputs under <out>/pose_track/:
  track.csv, pose_summary.json, overlays/pose_*.png, signals.png,
  trajectory_paths.png, nib_paths/nib_k*.csv
All --roi / --anchor-roi values are x,y,width,height in full-frame pixels.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception as exc:  # pragma: no cover
    cv2 = None
    _CV2_ERR = exc
else:
    _CV2_ERR = None

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as exc:  # pragma: no cover
    Image = ImageDraw = ImageFont = None
    _PIL_ERR = exc
else:
    _PIL_ERR = None


def fail(msg: str) -> None:
    raise SystemExit(f"[error] {msg}")


def parse_roi(value: str | None, name: str) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(round(float(x))) for x in value.replace(" ", ",").split(",") if x.strip()]
    if len(parts) != 4:
        fail(f"{name} must be x,y,width,height")
    x, y, w, h = parts
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        fail(f"invalid {name}")
    return x, y, w, h


def parse_hsv(value: str, name: str) -> tuple[int, int, int]:
    parts = [int(round(float(x))) for x in value.replace(" ", ",").split(",") if x.strip()]
    if len(parts) != 3:
        fail(f"{name} must be H,S,V (0-179, 0-255, 0-255)")
    return parts[0], parts[1], parts[2]


def smooth_gaussian(a: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return a.copy()
    k = max(1, int(round(3 * sigma)))
    x = np.arange(-k, k + 1)
    w = np.exp(-0.5 * (x / sigma) ** 2)
    w /= w.sum()
    return np.convolve(np.pad(a, (k, k), mode="edge"), w, mode="valid")[: len(a)]


def load_font(size: int = 15):
    if ImageFont is None:
        return None
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        try:
            return ImageFont.load_default()
        except Exception:
            return None


def draw_signals(rows: list[dict], out_path: Path, validation: dict | None) -> None:
    if Image is None or not rows:
        return
    font = load_font(14)
    t = np.array([r["time_s"] for r in rows], dtype=float)
    series = [
        ("cap centroid x", np.array([r["cx"] for r in rows], dtype=float)),
        ("cap centroid y", np.array([r["cy"] for r in rows], dtype=float)),
        ("axis angle deg", np.array([r["axis_angle_deg"] for r in rows], dtype=float)),
        ("cap length px", np.array([r["cap_len"] for r in rows], dtype=float)),
    ]
    if any(r["anchor_source"] == "optical_flow" for r in rows):
        series.append((
            "anchor offset proj/cap_len",
            np.array([r["anchor_proj_per_cap"] if r["anchor_lk"] else np.nan for r in rows], dtype=float),
        ))
    W, H = 1500, 180 * len(series) + 20
    img = Image.new("RGB", (W, H), (15, 17, 22))
    d = ImageDraw.Draw(img)
    for k, (name, vals) in enumerate(series):
        x0, y0, x1, y1 = 60, 12 + k * 180, 1470, 12 + k * 180 + 162
        d.rectangle([x0, y0, x1, y1], outline=(60, 66, 80))
        v = vals[np.isfinite(vals)]
        if v.size == 0:
            continue
        vmin, vmax = float(v.min()), float(v.max())
        rng = (vmax - vmin) or 1.0
        d.text((x0 + 6, y0 + 4), f"{name} [{vmin:.2f},{vmax:.2f}]", fill=(230, 235, 245), font=font)
        pts = []
        for tv, vv in zip(t, vals):
            if not np.isfinite(vv):
                continue
            xx = x0 + 10 + (tv - t[0]) / max(1e-9, t[-1] - t[0]) * (x1 - x0 - 20)
            yy = y1 - 12 - (vv - vmin) / rng * (y1 - y0 - 30)
            pts.append((xx, yy))
        for i in range(1, len(pts)):
            d.line([pts[i - 1], pts[i]], fill=(56, 189, 248), width=2)
        for sec in np.arange(0, t[-1] + 0.001, 0.5):
            xx = x0 + 10 + sec / max(1e-9, t[-1] - t[0]) * (x1 - x0 - 20)
            d.line([xx, y1 - 8, xx, y1 - 2], fill=(150, 160, 175))
            d.text((xx - 6, y1 + 2), f"{sec:.1f}", fill=(170, 180, 195), font=font)
    if validation:
        txt = f"anchor frames={validation.get('frames_used')} ratio mean={validation.get('proj_per_cap_mean')} perp mean={validation.get('perp_per_cap_mean')}"
        d.text((60, H - 16), txt, fill=(255, 220, 100), font=font)
    img.save(out_path)


def draw_paths(t: np.ndarray, paths: list[dict], out_path: Path) -> None:
    if Image is None:
        return
    font = load_font(15)
    n = len(paths)
    cols = min(3, n)
    rows = int(math.ceil(n / cols))
    W, H = 560 * cols + 10, 600 * rows + 10
    img = Image.new("RGB", (W, H), (250, 248, 242))
    d = ImageDraw.Draw(img)
    for idx, item in enumerate(paths):
        x0 = 10 + (idx % cols) * 560
        y0 = 10 + (idx // cols) * 600
        x1, y1 = x0 + 550, y0 + 590
        d.rectangle([x0, y0, x1, y1], outline=(150, 150, 155))
        d.text((x0 + 6, y0 + 5), f"k={item['k']}: nib=anchor+k*cap_len", fill=(40, 40, 50), font=font)
        xr, yr = item["xr"], item["yr_detrended"]
        minx, maxx = float(xr.min()), float(xr.max())
        miny, maxy = float(yr.min()), float(yr.max())
        pad = 45
        sc = min((x1 - x0 - 2 * pad) / max(1e-9, maxx - minx), (y1 - y0 - 2 * pad) / max(1e-9, maxy - miny))
        ox = x0 + (x1 - x0 - (maxx - minx) * sc) / 2
        oy = y0 + 24 + (y1 - y0 - 24 - (maxy - miny) * sc) / 2
        S = lambda px, py: (ox + (px - minx) * sc, oy + (py - miny) * sc)
        pts = [S(a, b) for a, b in zip(xr, yr)]
        for j in range(1, len(pts)):
            d.line([pts[j - 1], pts[j]], fill=(20, 20, 25), width=5)
        if len(pts):
            p0, p1 = pts[0], pts[-1]
            d.ellipse([p0[0] - 6, p0[1] - 6, p0[0] + 6, p0[1] + 6], outline=(0, 120, 220), width=3)
            d.ellipse([p1[0] - 6, p1[1] - 6, p1[0] + 6, p1[1] + 6], outline=(220, 50, 40), width=3)
        # sparse time ticks
        for tm in np.arange(0.5, float(t[-1]), 0.5):
            i = int(np.argmin(np.abs(t - tm)))
            p = S(xr[i], yr[i])
            d.ellipse([p[0] - 3, p[1] - 3, p[0] + 3, p[1] + 3], fill=(80, 80, 80))
            d.text((p[0] + 4, p[1] - 10), f"{tm:.1f}", fill=(140, 60, 50), font=font)
    img.save(out_path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--roi", type=str, default=None, help="cap/pen mask ROI x,y,w,h in full-frame pixels")
    p.add_argument("--method", choices=["dark", "hsv"], default="dark")
    p.add_argument("--gray-threshold", type=int, default=45, help="dark mask: gray < threshold")
    p.add_argument("--hsv-low", type=str, default="0,145,100")
    p.add_argument("--hsv-high", type=str, default="20,255,255")
    p.add_argument("--min-area", type=float, default=150.0)
    p.add_argument("--anchor-roi", type=str, default=None, help="full-frame ROI for optical-flow lower anchor features")
    p.add_argument("--anchor-max-corners", type=int, default=80)
    p.add_argument("--anchor-quality", type=float, default=0.01)
    p.add_argument("--anchor-min-distance", type=float, default=6.0)
    p.add_argument("--k", type=str, default="0.4,0.6,0.8", help="comma-separated nib distances in cap lengths from anchor")
    p.add_argument("--smoothing", type=float, default=1.4, help="gaussian smoothing sigma in frames")
    p.add_argument("--overlay-count", type=int, default=5)
    args = p.parse_args()

    if cv2 is None:
        fail(f"opencv-python required: {_CV2_ERR}")
    video = Path(args.video)
    if not video.exists():
        fail(f"video not found: {video}")
    out = Path(args.out) / "pose_track"
    out.mkdir(parents=True, exist_ok=True)
    overlays_dir = out / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)
    nib_dir = out / "nib_paths"
    nib_dir.mkdir(parents=True, exist_ok=True)
    roi = parse_roi(args.roi, "--roi")
    anchor_roi = parse_roi(args.anchor_roi, "--anchor-roi")
    hsv_low = np.array(parse_hsv(args.hsv_low, "--hsv-low"), dtype=np.uint8)
    hsv_high = np.array(parse_hsv(args.hsv_high, "--hsv-high"), dtype=np.uint8)
    ks = [float(x) for x in args.k.replace(" ", ",").split(",") if x.strip()]
    font = load_font(16)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        fail(f"could not open video: {video}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total / fps if total and fps else 0.0
    start = max(0.0, args.start)
    end = min(args.end if args.end is not None else duration, duration) if duration else (args.end or 0.0)
    if end <= start:
        fail("--end must be greater than --start")
    start_f = int(round(start * fps))
    end_f = int(round(end * fps))
    overlay_frames = set(int(round(start_f + (end_f - 1 - start_f) * f)) for f in np.linspace(0, 1, max(1, args.overlay_count)))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    cur = start_f
    prev_gray_full = None
    cur_pts = None
    alive = None
    lk_enabled = anchor_roi is not None
    lk_init_failed = False
    rows: list[dict] = []

    while cur < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        H_full, W_full = gray_full.shape[:2]

        # 1) optical-flow lower anchor
        lk_x = lk_y = float("nan")
        lk_alive = 0
        if lk_enabled and not lk_init_failed:
            if cur == start_f:
                ax, ay, aw, ah = anchor_roi
                ax2, ay2 = min(W_full, ax + aw), min(H_full, ay + ah)
                mask = np.zeros_like(gray_full)
                mask[max(0, ay):ay2, max(0, ax):ax2] = 255
                pts = cv2.goodFeaturesToTrack(
                    gray_full, maxCorners=args.anchor_max_corners, qualityLevel=args.anchor_quality,
                    minDistance=args.anchor_min_distance, mask=mask, blockSize=7,
                )
                if pts is not None and len(pts) >= 3:
                    cur_pts = pts.reshape(-1, 2).astype(np.float32)
                    alive = np.ones(len(cur_pts), dtype=bool)
                    lk_x, lk_y = np.median(cur_pts, axis=0)
                    lk_alive = len(cur_pts)
                else:
                    lk_init_failed = True
            elif cur_pts is not None and alive is not None:
                nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                    prev_gray_full, gray_full, cur_pts.reshape(-1, 1, 2), None,
                    winSize=(21, 21), maxLevel=3,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
                )
                back, st2, _ = cv2.calcOpticalFlowPyrLK(
                    gray_full, prev_gray_full, nxt, None, winSize=(21, 21), maxLevel=3,
                )
                nxt2 = nxt.reshape(-1, 2)
                back2 = back.reshape(-1, 2)
                fb = np.linalg.norm(back2 - cur_pts, axis=1)
                good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.5)
                alive &= good
                cur_pts = nxt2
                lk_alive = int(alive.sum())
                if lk_alive >= 3:
                    lk_x, lk_y = np.median(cur_pts[alive], axis=0)

        # 2) cap/pen pose from mask
        ox, oy = (roi[0], roi[1]) if roi else (0, 0)
        crop = frame[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]] if roi else frame
        if args.method == "dark":
            gray_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            mask = (gray_crop < args.gray_threshold).astype(np.uint8) * 255
        else:
            hsv_crop = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv_crop, hsv_low, hsv_high)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        row = None
        c = None
        mean = None
        axis = None
        top = bot = None
        if contours:
            c = max(contours, key=cv2.contourArea)
            area = float(cv2.contourArea(c))
            if area >= args.min_area:
                pts = c.reshape(-1, 2).astype(np.float32)
                mean = pts.mean(axis=0)
                cov = np.cov((pts - mean).T)
                vals, vecs = np.linalg.eigh(cov)
                axis = vecs[:, int(np.argmax(vals))].astype(np.float32)
                if axis[1] < 0:
                    axis = -axis
                proj = (pts - mean) @ axis
                top = mean + axis * float(proj.min())
                bot = mean + axis * float(proj.max())
                cap_len = float(proj.max() - proj.min())
                angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
                cx, cy = float(mean[0] + ox), float(mean[1] + oy)
                top_xy = (float(top[0] + ox), float(top[1] + oy))
                bot_xy = (float(bot[0] + ox), float(bot[1] + oy))
                has_lk = np.isfinite(lk_x) and np.isfinite(lk_y) and lk_alive >= 3
                if has_lk:
                    anchor_x, anchor_y = float(lk_x), float(lk_y)
                    anchor_source = "optical_flow"
                else:
                    anchor_x, anchor_y = bot_xy
                    anchor_source = "cap_bottom"
                ux, uy = float(axis[0]), float(axis[1])
                vx, vy = anchor_x - cx, anchor_y - cy
                proj_a = vx * ux + vy * uy
                perp_a = -vx * uy + vy * ux
                row = {
                    "frame": cur,
                    "time_s": round(cur / fps, 4),
                    "cx": round(cx, 2),
                    "cy": round(cy, 2),
                    "cap_len": round(cap_len, 2),
                    "axis_angle_deg": round(angle, 2),
                    "axis_dx": round(ux, 5),
                    "axis_dy": round(uy, 5),
                    "top_x": round(top_xy[0], 2),
                    "top_y": round(top_xy[1], 2),
                    "bottom_x": round(bot_xy[0], 2),
                    "bottom_y": round(bot_xy[1], 2),
                    "area_px": round(area, 1),
                    "anchor_x": round(anchor_x, 2),
                    "anchor_y": round(anchor_y, 2),
                    "anchor_source": anchor_source,
                    "anchor_lk": bool(has_lk),
                    "anchor_alive": int(lk_alive),
                    "anchor_proj_per_cap": round(proj_a / max(cap_len, 1e-6), 4),
                    "anchor_perp_per_cap": round(perp_a / max(cap_len, 1e-6), 4),
                }
                rows.append(row)
                if cur in overlay_frames:
                    vis = frame.copy()
                    cv2.drawContours(vis, [c + np.array([[[ox, oy]]], dtype=np.int32)], -1, (0, 255, 0), 2)
                    p_top = (int(round(top[0] + ox)), int(round(top[1] + oy)))
                    p_bot = (int(round(bot[0] + ox)), int(round(bot[1] + oy)))
                    cv2.line(vis, p_top, p_bot, (255, 0, 0), 3)
                    cv2.circle(vis, (int(round(anchor_x)), int(round(anchor_y))), 7, (0, 0, 255), -1)
                    if has_lk and cur_pts is not None and alive is not None:
                        for px, py in cur_pts[alive]:
                            cv2.circle(vis, (int(round(px)), int(round(py))), 2, (0, 255, 255), -1)
                    cv2.putText(
                        vis,
                        f"t={cur / fps:.2f}s src={anchor_source} alive={lk_alive}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2,
                    )
                    cv2.imwrite(str(overlays_dir / f"pose_{cur:04d}_t{cur / fps:.2f}s.png"), vis)

        prev_gray_full = gray_full
        cur += 1
    cap.release()

    if not rows:
        fail("no frames matched the mask; adjust --roi / --method / --gray-threshold / --hsv-low / --hsv-high")

    # arrays + smoothing
    t = np.array([r["time_s"] for r in rows], dtype=float)
    cx = np.array([r["cx"] for r in rows], dtype=float)
    cy = np.array([r["cy"] for r in rows], dtype=float)
    ang = np.unwrap(np.deg2rad(np.array([r["axis_angle_deg"] for r in rows], dtype=float)))
    cl = np.array([r["cap_len"] for r in rows], dtype=float)
    ax = np.array([r["anchor_x"] for r in rows], dtype=float)
    ay = np.array([r["anchor_y"] for r in rows], dtype=float)
    scx, scy, sang, scl, sax, say = (
        smooth_gaussian(cx, args.smoothing),
        smooth_gaussian(cy, args.smoothing),
        smooth_gaussian(ang, args.smoothing),
        smooth_gaussian(cl, args.smoothing),
        smooth_gaussian(ax, args.smoothing),
        smooth_gaussian(ay, args.smoothing),
    )

    lk_rows = [r for r in rows if r["anchor_lk"]]
    validation = None
    if lk_rows:
        proj_ratios = np.array([r["anchor_proj_per_cap"] for r in lk_rows], dtype=float)
        perp_ratios = np.array([r["anchor_perp_per_cap"] for r in lk_rows], dtype=float)
        alive_vals = np.array([r["anchor_alive"] for r in lk_rows], dtype=float)
        validation = {
            "frames_used": len(lk_rows),
            "proj_per_cap_mean": round(float(proj_ratios.mean()), 4),
            "proj_per_cap_std": round(float(proj_ratios.std()), 4),
            "perp_per_cap_mean": round(float(perp_ratios.mean()), 4),
            "perp_per_cap_std": round(float(perp_ratios.std()), 4),
            "anchor_alive_min": int(alive_vals.min()),
            "anchor_alive_median": float(np.median(alive_vals)),
        }

    csv_path = out / "track.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # nib paths for each k
    paths = []
    for k in ks:
        nx = sax + k * scl * np.cos(sang)
        ny = say + k * scl * np.sin(sang)
        vx, vy = float(nx[-1] - nx[0]), float(ny[-1] - ny[0])
        rot = -math.atan2(vy, vx) if math.hypot(vx, vy) > 1e-6 else 0.0
        c, s = math.cos(rot), math.sin(rot)
        xr = (nx - nx[0]) * c - (ny - ny[0]) * s
        yr0 = (nx - nx[0]) * s + (ny - ny[0]) * c
        bins = np.linspace(xr.min(), xr.max(), 26)
        bx, by = [], []
        for j in range(len(bins) - 1):
            m = (xr >= bins[j]) & (xr < bins[j + 1])
            if int(m.sum()) >= 3:
                bx.append((bins[j] + bins[j + 1]) / 2)
                by.append(float(yr0[m].max()))
        if len(bx) >= 4:
            coef = np.polyfit(np.array(bx), np.array(by), 1)
        else:
            coef = np.array([0.0, float(np.median(yr0))])
        yr = yr0 - (coef[0] * xr + coef[1])
        k_csv = nib_dir / f"nib_k{k:g}.csv"
        np.savetxt(
            k_csv,
            np.column_stack([t, nx, ny, xr, yr]),
            delimiter=",",
            header="time_s,nib_x_raw,nib_y_raw,x_rot,y_detrended",
            comments="",
            fmt="%.4f",
        )
        paths.append({"k": k, "xr": xr, "yr_detrended": yr, "csv": str(k_csv), "baseline_slope": round(float(coef[0]), 4)})

    trajectory_png = out / "trajectory_paths.png"
    draw_paths(t, paths, trajectory_png)
    signals_png = out / "signals.png"
    draw_signals(rows, signals_png, validation)

    summary = {
        "source": str(video.resolve()),
        "window_s": [round(start, 3), round(end, 3)],
        "roi": list(roi) if roi else None,
        "method": args.method,
        "anchor_roi": list(anchor_roi) if anchor_roi else None,
        "frames_tracked": len(rows),
        "fps": round(fps, 3),
        "anchor_sources": {
            "optical_flow": sum(1 for r in rows if r["anchor_source"] == "optical_flow"),
            "cap_bottom": sum(1 for r in rows if r["anchor_source"] == "cap_bottom"),
        },
        "anchor_validation": validation,
        "k_values": ks,
        "paths": [{"k": p["k"], "csv": p["csv"], "baseline_slope": p["baseline_slope"]} for p in paths],
        "outputs": {
            "track_csv": str(csv_path),
            "signals_png": str(signals_png),
            "trajectory_paths_png": str(trajectory_png),
            "overlays": sorted(str(p) for p in overlays_dir.glob("*.png")),
        },
        "caveats": [
            "axis is oriented toward increasing image y (nib assumed below the tracked cap); for another camera angle verify overlays and axis sign.",
            "optical_flow anchor can drift or die under occlusion/blur; inspect overlays and anchor_alive; validation is only on frames with anchor_lk=true.",
            "k is a hypothesis sweep (nib distance in projected cap lengths); do not treat one k as ground truth without corroborating strokes/audio.",
            "projection/perspective and baseline slope are not fully undone; compare topology across k and aspect variants before reading text.",
        ],
    }
    (out / "pose_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
