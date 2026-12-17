#!/usr/bin/env python3
"""Track a colored pen body / marker in a local video and export trajectory evidence.

This is an optional helper for the pen-barrel handwriting workflow. It selects the
largest blob inside an HSV color range, fits its principal axis, and records the
visible top point, bottom point, angle and area for each frame.

Usage example (orange pen, ROI excludes burned-in captions):
  python pen_tail_track.py video.mp4 --out out --start 0 --end 10.6 \
      --roi 0,150,720,425 --hsv-low 0,145,100 --hsv-high 20,255,255 \
      --extension 250,350,450
Outputs: track.csv, track_summary.json, overlays/*.png, trajectory_top.png,
trajectory_extensions.png, signals.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

try:
    import cv2
except Exception as exc:  # pragma: no cover
    cv2 = None
    _ERR = exc
else:
    _ERR = None

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception as exc:  # pragma: no cover
    Image = ImageDraw = ImageFont = None
    _PIL_ERR = exc
else:
    _PIL_ERR = None


def fail(msg: str) -> None:
    raise SystemExit(f"[error] {msg}")


def parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(round(float(x))) for x in value.replace(" ", ",").split(",") if x.strip()]
    if len(parts) != 4:
        fail("--roi must be x,y,width,height")
    x, y, w, h = parts
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        fail("invalid --roi values")
    return x, y, w, h


def parse_hsv(value: str, name: str) -> tuple[int, int, int]:
    parts = [int(round(float(x))) for x in value.replace(" ", ",").split(",") if x.strip()]
    if len(parts) != 3:
        fail(f"{name} must be H,S,V (OpenCV 0-179, 0-255, 0-255)")
    return parts[0], parts[1], parts[2]


def load_font(size: int = 16):
    if ImageFont is None:
        return None
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        try:
            return ImageFont.load_default()
        except Exception:
            return None


def time_color(frac: float) -> tuple[int, int, int]:
    stops = [
        (0.0, (40, 80, 255)),
        (0.25, (0, 220, 230)),
        (0.5, (40, 230, 80)),
        (0.75, (255, 220, 40)),
        (1.0, (255, 50, 40)),
    ]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if frac <= b:
            u = (frac - a) / (b - a) if b > a else 0.0
            return tuple(int(ca[i] * (1 - u) + cb[i] * u) for i in range(3))
    return stops[-1][1]


def draw_path_panel(
    draw: "ImageDraw.ImageDraw",
    pts: np.ndarray,
    box: tuple[int, int, int, int],
    title: str,
    font,
    x_label: str = "x",
    y_label: str = "y",
) -> None:
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    if len(pts) == 0:
        return
    draw.rectangle([x0, y0, x1, y1], outline=(60, 66, 80))
    draw.text((x0 + 8, y0 + 6), title, fill=(230, 235, 245), font=font)
    px, py = pts[:, 0], pts[:, 1]
    minx, maxx = float(px.min()), float(px.max())
    miny, maxy = float(py.min()), float(py.max())
    if maxx - minx < 1e-9:
        maxx = minx + 1.0
    if maxy - miny < 1e-9:
        maxy = miny + 1.0
    pad_l, pad_r, pad_t, pad_b = 50, 18, 30, 30
    sx = lambda x: x0 + pad_l + (x - minx) / (maxx - minx) * (pw - pad_l - pad_r)
    sy = lambda y: y0 + pad_t + (1 - (y - miny) / (maxy - miny)) * (ph - pad_t - pad_b)
    for gx in np.linspace(minx, maxx, 5):
        draw.line([sx(gx), y0 + pad_t, sx(gx), y1 - pad_b], fill=(32, 36, 46))
    for gy in np.linspace(miny, maxy, 5):
        draw.line([x0 + pad_l, sy(gy), x1 - pad_r, sy(gy)], fill=(32, 36, 46))
    draw.text((x0 + pad_l, y1 - pad_b + 5), f"{minx:.1f} .. {maxx:.1f} {x_label}", fill=(150, 160, 175), font=font)
    draw.text((x0 + 4, y0 + pad_t), f"{maxy:.1f}", fill=(150, 160, 175), font=font)
    draw.text((x0 + 4, y1 - pad_b - 14), f"{miny:.1f}", fill=(150, 160, 175), font=font)
    n = len(pts)
    for i in range(1, n):
        draw.line([sx(px[i - 1]), sy(py[i - 1]), sx(px[i]), sy(py[i])], fill=time_color(i / max(1, n - 1)), width=2)
    if n:
        draw.ellipse([sx(px[0]) - 4, sy(py[0]) - 4, sx(px[0]) + 4, sy(py[0]) + 4], fill=(0, 255, 255))
        draw.ellipse([sx(px[-1]) - 4, sy(py[-1]) - 4, sx(px[-1]) + 4, sy(py[-1]) + 4], fill=(255, 255, 255))
        draw.text((sx(px[0]) + 6, sy(py[0])), "start", fill=(0, 255, 255), font=font)
        draw.text((sx(px[-1]) + 6, sy(py[-1])), "end", fill=(240, 240, 240), font=font)


def draw_signal_panel(draw, t: np.ndarray, values: np.ndarray, box, title: str, font) -> None:
    x0, y0, x1, y1 = box
    pw, ph = x1 - x0, y1 - y0
    draw.rectangle([x0, y0, x1, y1], outline=(60, 66, 80))
    draw.text((x0 + 8, y0 + 4), title, fill=(230, 235, 245), font=font)
    vmin, vmax = float(values.min()), float(values.max())
    rng = vmax - vmin or 1.0
    tmin, tmax = float(t.min()), float(t.max())
    trng = tmax - tmin or 1.0
    pad_l, pad_r, pad_t, pad_b = 50, 16, 28, 22
    pts = []
    for ti, vi in zip(t, values):
        x = x0 + pad_l + (ti - tmin) / trng * (pw - pad_l - pad_r)
        y = y0 + ph - pad_b - (vi - vmin) / rng * (ph - pad_t - pad_b)
        pts.append((x, y))
    for i in range(1, len(pts)):
        draw.line([pts[i - 1], pts[i]], fill=(56, 189, 248), width=2)
    draw.text((x0 + pad_l, y1 - pad_b + 4), f"{tmin:.2f}s .. {tmax:.2f}s", fill=(150, 160, 175), font=font)
    draw.text((x0 + 4, y0 + pad_t), f"{vmax:.1f}", fill=(150, 160, 175), font=font)
    draw.text((x0 + 4, y1 - pad_b - 12), f"{vmin:.1f}", fill=(150, 160, 175), font=font)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video")
    p.add_argument("--out", required=True)
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--roi", type=str, default=None, help="crop x,y,width,height in source pixels before tracking")
    p.add_argument("--hsv-low", type=str, default="0,145,100")
    p.add_argument("--hsv-high", type=str, default="20,255,255")
    p.add_argument("--min-area", type=float, default=150.0)
    p.add_argument("--extension", type=str, default="250,350,450", help="comma-separated virtual tip lengths (px) to plot")
    p.add_argument("--max-frames", type=int, default=0, help="optional cap for long clips (0 = no cap)")
    args = p.parse_args()

    if cv2 is None:
        fail(f"opencv-python is required: {_ERR}")
    if Image is None:
        fail(f"Pillow is required for plots: {_PIL_ERR}")

    video = Path(args.video)
    if not video.exists():
        fail(f"video not found: {video}")
    out = Path(args.out) / "pen_track"
    out.mkdir(parents=True, exist_ok=True)
    overlay_dir = out / "overlays"
    overlay_dir.mkdir(parents=True, exist_ok=True)
    roi = parse_roi(args.roi)
    hsv_low = np.array(parse_hsv(args.hsv_low, "--hsv-low"), dtype=np.uint8)
    hsv_high = np.array(parse_hsv(args.hsv_high, "--hsv-high"), dtype=np.uint8)
    extension_lengths = [float(x) for x in args.extension.split(",") if x.strip()]
    font = load_font(15)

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
    if args.max_frames and end_f - start_f > args.max_frames:
        step = (end_f - start_f) / args.max_frames
        wanted = {int(round(start_f + i * step)) for i in range(args.max_frames)}
    else:
        wanted = set(range(start_f, end_f))

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    cur = start_f
    rows: list[dict[str, float]] = []
    overlay_frames: dict[int, float] = {}
    for frac in (0.08, 0.28, 0.5, 0.72, 0.92):
        tf = start + (end - start) * frac
        overlay_frames[int(round(tf * fps))] = tf
    overlay_saved = 0
    while cur < end_f:
        ok, frame = cap.read()
        if not ok:
            break
        if cur in wanted:
            ox, oy = (roi[0], roi[1]) if roi else (0, 0)
            crop = frame[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]] if roi else frame
            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
            mask = cv2.inRange(hsv, hsv_low, hsv_high)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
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
                    angle = math.degrees(math.atan2(float(axis[1]), float(axis[0])))
                    t = cur / fps
                    rows.append({
                        "frame": cur,
                        "time_s": round(t, 4),
                        "top_x": round(float(top[0] + ox), 2),
                        "top_y": round(float(top[1] + oy), 2),
                        "bottom_x": round(float(bot[0] + ox), 2),
                        "bottom_y": round(float(bot[1] + oy), 2),
                        "centroid_x": round(float(mean[0] + ox), 2),
                        "centroid_y": round(float(mean[1] + oy), 2),
                        "axis_angle_deg": round(angle, 2),
                        "area_px": round(area, 1),
                    })
                    # Save a few overlays at evenly spaced timestamps.
                    if cur in overlay_frames:
                        vis = crop.copy()
                        cv2.drawContours(vis, [c], -1, (0, 255, 0), 1)
                        p_top = tuple(np.round(top).astype(int))
                        p_bot = tuple(np.round(bot).astype(int))
                        cv2.line(vis, p_top, p_bot, (255, 0, 0), 2)
                        cv2.circle(vis, p_top, 5, (0, 0, 255), -1)
                        cv2.putText(vis, f"t={t:.2f}s angle={angle:.1f}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                        cv2.imwrite(str(overlay_dir / f"track_{overlay_saved:02d}_t{t:.2f}s.png"), vis)
                        overlay_saved += 1
        cur += 1
    cap.release()
    if not rows:
        fail("no frames matched the HSV range; adjust --hsv-low/--hsv-high or --roi")

    csv_path = out / "track.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    arr = lambda key: np.array([r[key] for r in rows], dtype=np.float64)
    t = arr("time_s")
    tx, ty = arr("top_x"), arr("top_y")
    bx, by = arr("bottom_x"), arr("bottom_y")
    ang = np.deg2rad(arr("axis_angle_deg"))
    # axis direction (top -> bottom) unit vector
    ux, uy = np.cos(ang), np.sin(ang)
    # 1) main trajectory + extension panels
    W, H = 1500, 1000
    img = Image.new("RGB", (W, H), (15, 17, 22))
    d = ImageDraw.Draw(img)
    # top-left large-ish: top trajectory using aspect from data with equal units? use box scaling
    draw_path_panel(d, np.column_stack([tx, ty]), (10, 10, 740, 990), "Visible pen top point trajectory (color = time)", font, "x(px)", "y(px)")
    # right side: virtual tip trajectories under different extension lengths
    right_x0, right_x1 = 760, 1490
    panel_h = (980 - 20) // max(1, len(extension_lengths))
    for k, L in enumerate(extension_lengths):
        tip = np.column_stack([tx + L * ux, ty + L * uy])
        y0 = 10 + k * (panel_h + 5)
        draw_path_panel(d, tip, (right_x0, y0, right_x1, y0 + panel_h - 5), f"Virtual tip = top + {L:.0f}px along pen axis", font, "x(px)", "y(px)")
    img.save(out / "trajectory_top.png")
    if extension_lengths:
        # also save clean extensions sheet separately if many
        pass

    # 2) signals
    W2, H2 = 1400, 760
    img2 = Image.new("RGB", (W2, H2), (15, 17, 22))
    d2 = ImageDraw.Draw(img2)
    series = [
        ("top_x", tx),
        ("top_y", ty),
        ("axis_angle_deg", np.rad2deg(ang)),
        ("bottom_y", by),
    ]
    for k, (name, vals) in enumerate(series):
        y0 = 8 + k * 188
        draw_signal_panel(d2, t, vals, (10, y0, 1392, y0 + 176), f"{name} ({vals.min():.1f} .. {vals.max():.1f})", font)
    img2.save(out / "signals.png")

    summary = {
        "source": str(video.resolve()),
        "window_s": [round(start, 3), round(end, 3)],
        "roi": list(roi) if roi else None,
        "hsv_low": hsv_low.tolist(),
        "hsv_high": hsv_high.tolist(),
        "frames_tracked": len(rows),
        "fps": round(fps, 3),
        "top_x_range": [round(float(tx.min()), 2), round(float(tx.max()), 2)],
        "top_y_range": [round(float(ty.min()), 2), round(float(ty.max()), 2)],
        "angle_deg_range": [round(float(np.rad2deg(ang).min()), 2), round(float(np.rad2deg(ang).max()), 2)],
        "extension_lengths_px": extension_lengths,
        "outputs": {
            "csv": str(csv_path),
            "trajectory_plot": str(out / "trajectory_top.png"),
            "signals_plot": str(out / "signals.png"),
            "overlays": sorted(str(p) for p in overlay_dir.glob("*.png")),
        },
        "caveats": [
            "HSV blob is a heuristic: sleeves/background/hand may merge or split; inspect overlays.",
            "Trajectory is the visible pen top/base, not the hidden pen tip; extension along the axis is only a hypothesis to compare across lengths.",
            "Clipping at frame borders and perspective foreshortening distort late trajectories.",
        ],
    }
    (out / "track_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
