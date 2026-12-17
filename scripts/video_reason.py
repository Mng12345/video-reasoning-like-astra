#!/usr/bin/env python3
"""Turn a video into inspectable evidence for a language model.

Subcommands:
  probe       ffprobe metadata
  sheet       timestamped contact sheets
  frames      selected full/marked frames (optionally cropped)
  motion      motion-energy curve + long-exposure motion trails (for gesture / pen videos)
  audio       waveform, spectrogram, RMS envelope, active sound segments
  transcribe  optional local Whisper transcript (never installs anything)
  collect     probe + overview sheet + audio

Dependencies: ffmpeg, ffprobe; Python 3 with numpy, opencv-python, Pillow.
All outputs go under --out. No network access is performed by this script.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any, Iterable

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


# ---------- shared helpers ----------

def fail(message: str) -> "None":
    print(f"[error] {message}", file=sys.stderr)
    raise SystemExit(1)


def require_cv2() -> None:
    if cv2 is None:
        fail(f"opencv-python is required for this command: {_CV2_ERR}")


def require_bin(name: str) -> str:
    path = shutil.which(name)
    if not path:
        fail(f"{name} was not found in PATH")
    return path


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def write_json(path: str | Path, data: Any) -> None:
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    res = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if res.returncode != 0:
        tail = (res.stderr or res.stdout or "")[-2200:]
        fail(f"command failed ({res.returncode}): {' '.join(cmd)}\n{tail}")
    return res


def parse_roi(value: str | None) -> tuple[int, int, int, int] | None:
    if not value:
        return None
    parts = [int(round(float(p))) for p in value.replace(" ", ",").split(",") if p.strip() != ""]
    if len(parts) != 4:
        fail("--roi must be x,y,width,height in pixels")
    x, y, w, h = parts
    if x < 0 or y < 0 or w <= 0 or h <= 0:
        fail("--roi must have non-negative x/y and positive width/height")
    return x, y, w, h


def crop_frame(frame: np.ndarray, roi: tuple[int, int, int, int] | None) -> np.ndarray:
    if roi is None:
        return frame
    x, y, w, h = roi
    fh, fw = frame.shape[:2]
    x2, y2 = min(fw, x + w), min(fh, y + h)
    if x >= fw or y >= fh or x2 <= x or y2 <= y:
        fail(f"--roi {roi} is outside frame bounds {fw}x{fh}")
    return frame[y:y2, x:x2].copy()


def parse_fps(rate: str | None) -> float | None:
    if not rate:
        return None
    if "/" in rate:
        num, den = rate.split("/", 1)
        try:
            num_f, den_f = float(num), float(den)
            return round(num_f / den_f, 5) if den_f else None
        except ValueError:
            return None
    try:
        return round(float(rate), 5)
    except ValueError:
        return None


def probe_data(video: Path) -> dict[str, Any]:
    ffprobe = require_bin("ffprobe")
    if not video.exists():
        fail(f"video not found: {video}")
    res = run_cmd([
        ffprobe, "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(video),
    ])
    data = json.loads(res.stdout or "{}")
    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    info: dict[str, Any] = {
        "source": str(video.resolve()),
        "duration_s": float(fmt.get("duration") or (vs or {}).get("duration") or 0.0),
        "size_bytes": int(fmt.get("size") or video.stat().st_size),
        "bit_rate": int(fmt["bit_rate"]) if str(fmt.get("bit_rate", "")).isdigit() else None,
        "format_name": fmt.get("format_name"),
        "video": None,
        "audio": None,
    }
    if vs:
        info["video"] = {
            "codec": vs.get("codec_name"),
            "width": int(vs.get("width") or 0),
            "height": int(vs.get("height") or 0),
            "fps": parse_fps(vs.get("avg_frame_rate")) or parse_fps(vs.get("r_frame_rate")),
            "pix_fmt": vs.get("pix_fmt"),
            "nb_frames": int(vs["nb_frames"]) if str(vs.get("nb_frames", "")).isdigit() else None,
        }
    if aus:
        info["audio"] = {
            "codec": aus.get("codec_name"),
            "sample_rate": int(aus.get("sample_rate") or 0),
            "channels": int(aus.get("channels") or 0),
        }
    return info


def video_fps_and_duration(video: Path) -> tuple[float, float]:
    probe = probe_data(video)
    dur = probe["duration_s"]
    fps = (probe.get("video") or {}).get("fps") or 30.0
    if dur <= 0:
        fail("could not determine video duration")
    return float(fps), float(dur)


def read_frames_at_times(
    video: Path,
    times: Iterable[float],
    roi: tuple[int, int, int, int] | None = None,
) -> list[tuple[float, np.ndarray]]:
    """Sequentially decode from the earliest requested frame to the latest."""
    require_cv2()
    fps, dur = video_fps_and_duration(video)
    wanted = sorted(max(0.0, min(t, max(0.0, dur - 1.0 / max(fps, 1.0)))) for t in times)
    if not wanted:
        return []
    wanted_idx = sorted(set(int(round(t * fps)) for t in wanted))
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        fail(f"OpenCV could not open video: {video}")
    first_idx = wanted_idx[0]
    cap.set(cv2.CAP_PROP_POS_FRAMES, first_idx)
    cur = first_idx
    target_set = set(wanted_idx)
    found: dict[int, np.ndarray] = {}
    last_idx = wanted_idx[-1]
    while cur <= last_idx:
        ok, frame = cap.read()
        if not ok:
            break
        if cur in target_set:
            found[cur] = crop_frame(frame, roi)
        cur += 1
    cap.release()
    result: list[tuple[float, np.ndarray]] = []
    # Map each requested time to the nearest decoded frame, preserving request order.
    for t in wanted:
        idx = int(round(t * fps))
        if idx in found:
            result.append((t, found[idx]))
    if not result:
        fail("no frames could be decoded from the requested times")
    return result


def load_font(size: int = 16) -> Any:
    if ImageFont is None:
        return None
    try:
        return ImageFont.load_default(size=size)
    except Exception:
        try:
            return ImageFont.load_default()
        except Exception:
            return None


def to_pil(frame_bgr: np.ndarray) -> Any:
    if Image is None:
        fail(f"Pillow is required to compose sheets: {_PIL_ERR}")
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def draw_label(img: Any, text: str) -> Any:
    draw = ImageDraw.Draw(img)
    font = load_font(16)
    pad_x, pad_y = 6, 4
    try:
        bbox = draw.textbbox((0, 0), text, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    except Exception:
        tw, th = len(text) * 9, 16
    box_h = th + pad_y * 2
    draw.rectangle([0, 0, min(img.width, tw + pad_x * 2), box_h], fill=(0, 0, 0))
    draw.text((pad_x, pad_y), text, fill=(255, 255, 255), font=font)
    return img


def compose_sheet(
    images: list[tuple[str, np.ndarray]],
    out_path: Path,
    cols: int = 4,
    tile_width: int = 360,
    gap: int = 8,
) -> None:
    if not images:
        fail("no images to compose")
    if Image is None:
        fail(f"Pillow is required to compose sheets: {_PIL_ERR}")
    tiles: list[Any] = []
    for label, bgr in images:
        pil = to_pil(bgr)
        if pil.width != tile_width:
            h = max(1, int(round(pil.height * tile_width / pil.width)))
            pil = pil.resize((tile_width, h), Image.LANCZOS)
        tiles.append(draw_label(pil, label))
    cols = max(1, cols)
    rows = math.ceil(len(tiles) / cols)
    tile_h = max(t.height for t in tiles)
    sheet_w = cols * tile_width + (cols - 1) * gap
    sheet_h = rows * tile_h + (rows - 1) * gap
    sheet = Image.new("RGB", (sheet_w, sheet_h), (18, 18, 22))
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(tile, (c * (tile_width + gap), r * (tile_h + gap)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


# ---------- subcommands ----------

def cmd_probe(args: argparse.Namespace) -> None:
    video = Path(args.video)
    out = ensure_dir(args.out)
    info = probe_data(video)
    write_json(out / "probe.json", info)
    print(json.dumps(info, ensure_ascii=False, indent=2))


def cmd_sheet(args: argparse.Namespace) -> None:
    video = Path(args.video)
    out = ensure_dir(Path(args.out) / "sheets")
    fps, dur = video_fps_and_duration(video)
    start = max(0.0, args.start if args.start is not None else 0.0)
    end = args.end if args.end is not None else dur
    end = min(max(end, start + 1.0 / max(fps, 1.0)), dur)
    if args.interval and args.interval > 0:
        times = np.arange(start, end - 1e-6, args.interval).tolist()
        if not times:
            times = [start]
    else:
        count = max(1, args.tiles)
        times = np.linspace(start, max(start, end - 1.0 / max(fps, 1.0)), count).tolist()
    if args.max_frames and len(times) > args.max_frames:
        times = np.linspace(start, end, args.max_frames).tolist()
    roi = parse_roi(args.roi)
    frames = read_frames_at_times(video, times, roi)
    cols = max(1, args.cols)
    max_tiles = max(cols, args.max_tiles)
    pages = [frames[i:i + max_tiles] for i in range(0, len(frames), max_tiles)]
    outputs: list[dict[str, Any]] = []
    prefix = args.name or "sheet"
    for page_idx, page in enumerate(pages):
        items: list[tuple[str, np.ndarray]] = []
        for t, frame in page:
            label = f"{t:.2f}s  (f{int(round(t * fps))})"
            items.append((label, frame))
        suffix = "" if len(pages) == 1 else f"_{page_idx + 1:02d}"
        out_path = out / f"{prefix}{suffix}.png"
        compose_sheet(items, out_path, cols=cols, tile_width=args.tile_width, gap=args.gap)
        outputs.append({
            "path": str(out_path),
            "frames": len(items),
            "first_time_s": round(page[0][0], 3),
            "last_time_s": round(page[-1][0], 3),
        })
    write_json(out / f"{prefix}_index.json", {
        "source": str(video.resolve()),
        "window_s": [round(start, 3), round(end, 3)],
        "roi": list(roi) if roi else None,
        "times_s": [round(t, 3) for t, _ in frames],
        "pages": outputs,
    })
    print(json.dumps({"sheet_pages": outputs, "frame_count": len(frames)}, ensure_ascii=False, indent=2))


def parse_times_argument(value: str) -> list[float]:
    out = []
    for part in value.replace(" ", ",").split(","):
        if part.strip():
            out.append(float(part))
    return sorted(out)


def cmd_frames(args: argparse.Namespace) -> None:
    video = Path(args.video)
    out = ensure_dir(Path(args.out) / "frames")
    fps, dur = video_fps_and_duration(video)
    if args.times:
        times = parse_times_argument(args.times)
    else:
        start = max(0.0, args.start if args.start is not None else 0.0)
        end = min(args.end if args.end is not None else dur, dur)
        interval = args.interval if args.interval and args.interval > 0 else 0.5
        times = np.arange(start, max(start + 1e-6, end - 1e-6), interval).tolist()
    times = [max(0.0, min(t, max(0.0, dur - 1.0 / max(fps, 1.0)))) for t in times]
    roi = parse_roi(args.roi)
    frames = read_frames_at_times(video, times, roi)
    entries: list[dict[str, Any]] = []
    for i, (t, frame) in enumerate(frames):
        stamp = f"{t:08.3f}".replace(".", "_")
        path = out / f"{args.name or 'frame'}_{i:03d}_{stamp}s.png"
        cv2.imwrite(str(path), frame)
        entries.append({"time_s": round(t, 3), "path": str(path), "width": int(frame.shape[1]), "height": int(frame.shape[0])})
    write_json(out / f"{args.name or 'frame'}_index.json", {
        "source": str(video.resolve()),
        "roi": list(roi) if roi else None,
        "frames": entries,
    })
    print(json.dumps({"frames": entries}, ensure_ascii=False, indent=2))


def quintic_color(frac: float) -> np.ndarray:
    """Early = blue, middle = green/cyan, late = red (matches time order)."""
    frac = max(0.0, min(1.0, frac))
    stops = [
        (0.0, np.array([0.10, 0.30, 1.00])),
        (0.35, np.array([0.05, 0.95, 0.85])),
        (0.65, np.array([1.00, 0.90, 0.05])),
        (1.0, np.array([1.00, 0.12, 0.05])),
    ]
    for (a_t, a_c), (b_t, b_c) in zip(stops, stops[1:]):
        if frac <= b_t:
            u = (frac - a_t) / (b_t - a_t) if b_t > a_t else 0.0
            return a_c * (1 - u) + b_c * u
    return stops[-1][1]


def draw_line_chart(points: list[tuple[float, float]], out_path: Path, title: str) -> None:
    if Image is None or not points:
        return
    w, h = 1400, 360
    pad_l, pad_r, pad_t, pad_b = 70, 24, 40, 44
    img = Image.new("RGB", (w, h), (17, 19, 24))
    draw = ImageDraw.Draw(img)
    font = load_font(16)
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    x0, x1 = min(xs), max(xs)
    if x1 <= x0:
        x1 = x0 + 1.0
    y0, y1 = 0.0, max(ys) if max(ys) > 0 else 1.0
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def xy(x: float, y: float) -> tuple[float, float]:
        return (pad_l + (x - x0) / (x1 - x0) * pw, pad_t + (1 - (y - y0) / (y1 - y0)) * ph)

    draw.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], outline=(70, 76, 90))
    if len(points) > 1:
        poly = [xy(x, y) for x, y in points]
        draw.line(poly, fill=(56, 189, 248), width=2)
    draw.text((pad_l, 10), title, fill=(236, 240, 248), font=font)
    draw.text((pad_l, h - 28), f"{x0:.2f}s", fill=(160, 170, 185), font=font)
    end_lbl = f"{x1:.2f}s"
    try:
        bbox = draw.textbbox((0, 0), end_lbl, font=font)
        draw.text((pad_l + pw - (bbox[2] - bbox[0]), h - 28), end_lbl, fill=(160, 170, 185), font=font)
    except Exception:
        draw.text((pad_l + pw - 60, h - 28), end_lbl, fill=(160, 170, 185), font=font)
    ymax_lbl = f"{y1:.3g}"
    draw.text((6, pad_t - 4), ymax_lbl, fill=(160, 170, 185), font=font)
    img.save(out_path)


def find_peaks(times: list[float], values: list[float], min_sep: float, top_n: int) -> list[dict[str, float]]:
    if not values:
        return []
    arr = np.asarray(values, dtype=np.float64)
    order = np.argsort(arr)[::-1]
    picked: list[int] = []
    for idx in order:
        if arr[idx] <= 0:
            break
        if all(abs(times[idx] - times[j]) >= min_sep for j in picked):
            picked.append(int(idx))
        if len(picked) >= top_n:
            break
    return [{"time_s": round(times[i], 3), "value": round(float(arr[i]), 6)} for i in sorted(picked)]


def cmd_motion(args: argparse.Namespace) -> None:
    require_cv2()
    video = Path(args.video)
    out = ensure_dir(Path(args.out) / "motion")
    fps, dur = video_fps_and_duration(video)
    start = max(0.0, args.start if args.start is not None else 0.0)
    end = min(args.end if args.end is not None else dur, dur)
    if end <= start:
        fail("--end must be greater than --start")
    roi = parse_roi(args.roi)
    start_f = int(round(start * fps))
    end_f = int(round(end * fps))
    total_frames = max(1, int(round(dur * fps)))
    end_f = min(max(end_f, start_f + 1), total_frames)
    if args.max_frames and end_f - start_f > args.max_frames:
        step = (end_f - start_f) / args.max_frames
        frame_indices = [int(round(start_f + i * step)) for i in range(args.max_frames)]
    else:
        frame_indices = list(range(start_f, end_f))
    if not frame_indices:
        fail("no frames in requested motion window")

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        fail(f"OpenCV could not open video: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_indices[0])
    cur = frame_indices[0]
    wanted = set(frame_indices)
    prev_gray: np.ndarray | None = None
    accum_max: np.ndarray | None = None
    accum_rgb: np.ndarray | None = None
    overlay_base_bgr: np.ndarray | None = None
    energy_rows: list[dict[str, float]] = []
    first_frame_shape: tuple[int, int] | None = None
    total_processed = 0
    threshold = max(0, args.threshold)
    blur = max(1, args.blur)
    if blur % 2 == 0:
        blur += 1

    # Estimate the fraction of the motion window for each frame index.
    f_min, f_max = frame_indices[0], frame_indices[-1]
    span = max(1, f_max - f_min)

    while cur <= frame_indices[-1]:
        ok, frame = cap.read()
        if not ok:
            break
        if cur in wanted:
            cropped = crop_frame(frame, roi)
            gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
            if blur > 1:
                gray = cv2.GaussianBlur(gray, (blur, blur), 0)
            if first_frame_shape is None:
                first_frame_shape = gray.shape
                accum_max = np.zeros_like(gray, dtype=np.float32)
                accum_rgb = np.zeros((*gray.shape, 3), dtype=np.float32)
                overlay_base_bgr = cropped.copy()
            if prev_gray is not None and prev_gray.shape == gray.shape:
                diff = cv2.absdiff(gray, prev_gray).astype(np.float32)
                frac = (cur - f_min) / span if span else 0.0
                color = quintic_color(frac).astype(np.float32)
                if accum_max is not None and accum_rgb is not None:
                    np.maximum(accum_max, diff, out=accum_max)
                    norm = np.clip((diff - threshold) / max(1.0, 255.0 - threshold), 0.0, 1.0)
                    accum_rgb[:] = np.maximum(accum_rgb, norm[..., None] * color[None, None, :])
                mean_d = float(diff.mean())
                max_d = float(diff.max())
                changed = float((diff > threshold).mean()) if diff.size else 0.0
                t_actual = (cur / fps) if fps else cur
                energy_rows.append({
                    "frame": int(cur),
                    "time_s": float(t_actual),
                    "mean_abs_diff": mean_d,
                    "max_abs_diff": max_d,
                    "changed_ratio": changed,
                })
            prev_gray = gray
            total_processed += 1
        cur += 1
    cap.release()
    if accum_max is None or accum_rgb is None or overlay_base_bgr is None:
        fail("no frames could be processed for motion analysis")
    p99 = float(np.percentile(accum_max, 99.5)) or float(accum_max.max()) or 1.0
    normal = np.clip(accum_max / p99, 0.0, 1.0)
    heat = cv2.applyColorMap((normal * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cv2.imwrite(str(out / "motion_accumulate.png"), heat)
    temporal = np.clip(accum_rgb * 255.0, 0, 255).astype(np.uint8)
    temporal_bgr = cv2.cvtColor(temporal, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(out / "motion_temporal.png"), temporal_bgr)
    overlay = cv2.addWeighted(overlay_base_bgr, 0.42, heat, 0.58, 0)
    cv2.imwrite(str(out / "motion_overlay.png"), overlay)

    csv_path = out / "motion_energy.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["frame", "time_s", "mean_abs_diff", "max_abs_diff", "changed_ratio"])
        writer.writeheader()
        for row in energy_rows:
            writer.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})

    times = [r["time_s"] for r in energy_rows]
    means = [r["mean_abs_diff"] for r in energy_rows]
    peaks = find_peaks(times, means, min_sep=0.25, top_n=12)
    draw_line_chart(
        list(zip(times, means)),
        out / "motion_energy.png",
        "Frame-to-frame mean absolute difference (motion energy)",
    )
    summary = {
        "source": str(video.resolve()),
        "window_s": [round(start, 3), round(end, 3)],
        "roi": list(roi) if roi else None,
        "fps": fps,
        "processed_frames": total_processed,
        "threshold": threshold,
        "gaussian_blur_ksize": blur,
        "accumulate_peak": round(p99, 3),
        "motion_peaks": peaks,
        "outputs": {
            "accumulate": str(out / "motion_accumulate.png"),
            "temporal_color": str(out / "motion_temporal.png"),
            "overlay": str(out / "motion_overlay.png"),
            "energy_csv": str(csv_path),
            "energy_png": str(out / "motion_energy.png"),
        },
    }
    write_json(out / "motion_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def extract_mono_wav(video: Path, wav_path: Path, start: float, duration: float, ffmpeg: str) -> None:
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-ss", f"{max(0.0, start):.3f}", "-t", f"{max(0.01, duration):.3f}",
        "-i", str(video), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_path),
    ]
    run_cmd(cmd)


def analyze_audio(
    wav_path: Path,
    offset_start: float,
    db_threshold: float,
    window_ms: float,
    out_dir: Path,
) -> dict[str, Any]:
    with wave.open(str(wav_path), "rb") as w:
        sr = w.getframerate()
        nch = w.getnchannels()
        raw = w.readframes(w.getnframes())
        sampwidth = w.getsampwidth()
    if sampwidth != 2:
        fail("expected 16-bit PCM wav")
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1)
    if samples.size == 0:
        return {"duration_s": 0.0, "active_segments": [], "note": "empty audio"}
    win = max(1, int(sr * window_ms / 1000.0))
    nwin = max(1, len(samples) // win)
    usable = samples[: nwin * win].reshape(nwin, win)
    rms = np.sqrt(np.mean(usable * usable, axis=1) + 1e-12)
    times = offset_start + (np.arange(nwin) + 0.5) * (win / sr)
    peak = float(rms.max()) or 1.0
    db = 20.0 * np.log10(np.maximum(rms, 1e-9) / peak)
    active = db > db_threshold
    # merge active windows into segments
    segments: list[dict[str, Any]] = []
    in_seg = False
    seg_start = 0
    for i, flag in enumerate(active):
        if flag and not in_seg:
            in_seg = True
            seg_start = i
        elif not flag and in_seg:
            in_seg = False
            segments.append({"start": seg_start, "end": i})
    if in_seg:
        segments.append({"start": seg_start, "end": int(nwin)})
    # merge close segments (< 80 ms)
    merged: list[list[int]] = []
    gap_windows = max(1, int(0.08 / (window_ms / 1000.0)))
    for s in segments:
        if merged and s["start"] - merged[-1][1] <= gap_windows:
            merged[-1][1] = s["end"]
        else:
            merged.append([s["start"], s["end"]])
    out_segments = []
    for s, e in merged:
        seg_rms = rms[s:e]
        seg_db = db[s:e]
        peak_i = int(s + np.argmax(seg_db))
        start_t = offset_start + s * (win / sr)
        end_t = offset_start + e * (win / sr)
        if (end_t - start_t) < 0.03:
            continue
        out_segments.append({
            "start_s": round(float(start_t), 3),
            "end_s": round(float(end_t), 3),
            "duration_s": round(float(end_t - start_t), 3),
            "peak_db_rel": round(float(seg_db.max()), 2),
            "peak_time_s": round(float(times[peak_i]), 3),
            "mean_db_rel": round(float(seg_db.mean()), 2),
        })
    # Write envelope CSV
    env_csv = out_dir / "audio_envelope.csv"
    np.savetxt(env_csv, np.column_stack([times, rms, db]), delimiter=",", header="time_s,rms,db_rel_peak", comments="", fmt="%.6f")
    # energy peaks: RMS local maxima
    peaks = find_peaks(times.tolist(), rms.tolist(), min_sep=0.12, top_n=15)
    return {
        "sample_rate": sr,
        "duration_s": round(len(samples) / sr, 3),
        "window_ms": window_ms,
        "db_threshold_rel_peak": db_threshold,
        "peak_rms": round(float(peak), 6),
        "active_segments": out_segments,
        "rms_peaks": peaks,
        "envelope_csv": str(env_csv),
    }


def cmd_audio(args: argparse.Namespace) -> None:
    video = Path(args.video)
    probe = probe_data(video)
    if not probe.get("audio"):
        fail("video has no audio stream")
    out = ensure_dir(Path(args.out) / "audio")
    ffmpeg = require_bin("ffmpeg")
    dur = probe["duration_s"]
    start = max(0.0, args.start if args.start is not None else 0.0)
    end = min(args.end if args.end is not None else dur, dur)
    duration = max(0.05, end - start)
    wav_path = out / "audio_mono16k.wav"
    extract_mono_wav(video, wav_path, start, duration, ffmpeg)

    waveform_png = out / "waveform.png"
    run_cmd([
        ffmpeg, "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
        "-filter_complex",
        "[0:a]aformat=channel_layouts=mono,showwavespic=s=1600x320:colors=0x38bdf8",
        "-frames:v", "1", str(waveform_png),
    ])
    spectrogram_png = out / "spectrogram.png"
    run_cmd([
        ffmpeg, "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video),
        "-lavfi", "showspectrumpic=s=1600x640:legend=1:scale=log:fscale=log:color=fiery",
        "-frames:v", "1", str(spectrogram_png),
    ])
    analysis = analyze_audio(wav_path, start, args.db_threshold, args.window_ms, out)
    analysis.update({
        "source": str(video.resolve()),
        "window_s": [round(start, 3), round(end, 3)],
        "waveform": str(waveform_png),
        "spectrogram": str(spectrogram_png),
    })
    write_json(out / "audio_analysis.json", analysis)
    print(json.dumps(analysis, ensure_ascii=False, indent=2))


def cmd_transcribe(args: argparse.Namespace) -> None:
    video = Path(args.video)
    out = ensure_dir(Path(args.out) / "audio")
    ffmpeg = require_bin("ffmpeg")
    probe = probe_data(video)
    if not probe.get("audio"):
        fail("video has no audio stream")
    wav_path = out / "audio_mono16k.wav"
    if not wav_path.exists():
        dur = probe["duration_s"]
        start = max(0.0, args.start if args.start is not None else 0.0)
        end = min(args.end if args.end is not None else dur, dur)
        extract_mono_wav(video, wav_path, start, max(0.05, end - start), ffmpeg)
    cli = shutil.which("whisper") or shutil.which("whisper-ctranslate2")
    result: dict[str, Any] = {
        "source": str(video.resolve()),
        "status": "unavailable",
        "reason": "no local whisper CLI found in PATH; not installing automatically",
        "audio_wav": str(wav_path),
    }
    if cli:
        cmd = [cli, str(wav_path), "--model", args.model, "--output_format", "json", "--output_dir", str(out)]
        if args.language:
            cmd += ["--language", args.language]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
        if res.returncode != 0:
            result.update({"status": "error", "error": (res.stderr or res.stdout)[-1500:]})
        else:
            candidates = list(out.glob("*.json"))
            result.update({"status": "done", "cli": cli, "outputs": [str(p) for p in candidates]})
    write_json(out / "transcript_status.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


def cmd_collect(args: argparse.Namespace) -> None:
    video = Path(args.video)
    out = ensure_dir(args.out)
    info = probe_data(video)
    write_json(out / "probe.json", info)
    dur = info["duration_s"]
    start = max(0.0, args.start if args.start is not None else 0.0)
    end = min(args.end if args.end is not None else dur, dur)
    window = max(0.1, end - start)
    tiles = max(4, min(32, int(math.ceil(window / (args.sheet_interval or max(0.25, window / 24.0))))))
    sheet_args = argparse.Namespace(
        video=str(video), out=str(out), start=start, end=end,
        interval=args.sheet_interval, tiles=tiles, cols=4, tile_width=360,
        max_tiles=32, max_frames=64, gap=8, roi=args.roi, name="overview",
    )
    cmd_sheet(sheet_args)
    if info.get("audio"):
        audio_args = argparse.Namespace(
            video=str(video), out=str(out), start=start, end=end,
            db_threshold=-35.0, window_ms=20.0,
        )
        cmd_audio(audio_args)
    else:
        write_json(out / "audio" / "audio_analysis.json", {"status": "no_audio_stream"})
        print(json.dumps({"audio": "none"}))
    if args.motion:
        motion_args = argparse.Namespace(
            video=str(video), out=str(out), start=start, end=end,
            roi=args.roi, threshold=8, blur=5, max_frames=900,
        )
        cmd_motion(motion_args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("video", help="path to local video file")
        p.add_argument("--out", required=True, help="output directory for this task")

    p = sub.add_parser("probe", help="ffprobe video metadata")
    add_common(p)
    p.set_defaults(func=cmd_probe)

    p = sub.add_parser("sheet", help="timestamped contact sheet(s)")
    add_common(p)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--interval", type=float, default=None, help="seconds between tiles; default: evenly spaced --tiles")
    p.add_argument("--tiles", type=int, default=24)
    p.add_argument("--max-frames", type=int, default=120)
    p.add_argument("--max-tiles", type=int, default=32, help="max tiles per sheet page")
    p.add_argument("--cols", type=int, default=4)
    p.add_argument("--tile-width", type=int, default=360)
    p.add_argument("--gap", type=int, default=8)
    p.add_argument("--roi", type=str, default=None, help="crop x,y,width,height before composing")
    p.add_argument("--name", type=str, default="sheet")
    p.set_defaults(func=cmd_sheet)

    p = sub.add_parser("frames", help="save selected full-resolution frames")
    add_common(p)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--interval", type=float, default=0.5)
    p.add_argument("--times", type=str, default=None, help="comma-separated timestamps in seconds")
    p.add_argument("--roi", type=str, default=None)
    p.add_argument("--name", type=str, default="frame")
    p.set_defaults(func=cmd_frames)

    p = sub.add_parser("motion", help="motion-energy curve and long-exposure motion trails")
    add_common(p)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--roi", type=str, default=None)
    p.add_argument("--threshold", type=int, default=8, help="per-pixel abs-diff threshold 0-255")
    p.add_argument("--blur", type=int, default=5, help="Gaussian blur kernel size")
    p.add_argument("--max-frames", type=int, default=900)
    p.set_defaults(func=cmd_motion)

    p = sub.add_parser("audio", help="waveform, spectrogram, RMS envelope, active segments")
    add_common(p)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--db-threshold", type=float, default=-35.0, help="active threshold relative to peak RMS, dB")
    p.add_argument("--window-ms", type=float, default=20.0)
    p.set_defaults(func=cmd_audio)

    p = sub.add_parser("transcribe", help="optional local Whisper transcript")
    add_common(p)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--model", type=str, default="base")
    p.add_argument("--language", type=str, default=None)
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("collect", help="probe + overview sheet + audio (+ optional motion)")
    add_common(p)
    p.add_argument("--start", type=float, default=None)
    p.add_argument("--end", type=float, default=None)
    p.add_argument("--sheet-interval", type=float, default=None)
    p.add_argument("--roi", type=str, default=None)
    p.add_argument("--motion", action="store_true")
    p.set_defaults(func=cmd_collect)
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
