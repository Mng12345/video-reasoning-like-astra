#!/usr/bin/env python3
"""Filter audio, then extract time-aligned RMS envelope peaks/troughs for stroke analysis.

Examples:
  python audio_filter_events.py video.mp4 --out out \
      --start 0 --end 10.6 --highpass 300 --lowpass 7000 --denoise 24
  python audio_filter_events.py video.mp4 --out out --filters "highpass=f=500,lowpass=f=5000"

Outputs (under <out>/audio_filtered/):
  filtered.wav, waveform.png, spectrogram.png, envelope.csv, events.json
Always inspect events.json time_range_s against the requested window; never compare
envelope times computed with a different hop/window convention.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np


def fail(msg: str) -> None:
    print(f"[error] {msg}", file=sys.stderr)
    raise SystemExit(1)


def require_bin(name: str) -> str:
    p = shutil.which(name)
    if not p:
        fail(f"{name} not found in PATH")
    return p


def run_cmd(cmd: list[str]) -> subprocess.CompletedProcess:
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0:
        fail(f"command failed ({res.returncode}): {' '.join(cmd)}\n{(res.stderr or res.stdout)[-2000:]}")
    return res


def probe_audio(video: Path) -> dict:
    ffprobe = require_bin("ffprobe")
    if not video.exists():
        fail(f"video not found: {video}")
    res = run_cmd([ffprobe, "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(video)])
    data = json.loads(res.stdout or "{}")
    streams = data.get("streams") or []
    aus = next((s for s in streams if s.get("codec_type") == "audio"), None)
    vs = next((s for s in streams if s.get("codec_type") == "video"), None)
    fmt = data.get("format") or {}
    if not aus:
        fail("video has no audio stream")
    return {
        "video_duration_s": float(fmt.get("duration") or (vs or {}).get("duration") or 0.0),
        "audio_duration_s": float(aus.get("duration") or fmt.get("duration") or 0.0),
        "audio_start_s": float(aus.get("start_time") or 0.0),
        "audio_codec": aus.get("codec_name"),
        "audio_channels": int(aus.get("channels") or 1),
        "audio_sample_rate": int(aus.get("sample_rate") or 0),
    }


def parse_float_list(text: str) -> list[float]:
    return [float(x) for x in text.replace(" ", ",").split(",") if x.strip()]


def smooth_ma(arr: np.ndarray, n: int) -> np.ndarray:
    if n <= 1:
        return arr.copy()
    n = max(1, int(n))
    if n % 2 == 0:
        n += 1
    pad = n // 2
    padded = np.pad(arr, (pad, pad), mode="edge")
    kernel = np.ones(n) / n
    return np.convolve(padded, kernel, mode="valid")[: len(arr)]


def find_extrema(
    arr: np.ndarray,
    times: np.ndarray,
    hop_s: float,
    min_dist_s: float,
    min_prom_db: float,
    mode: str,
) -> list[dict]:
    """Lightweight local peak/trough detector with distance + prominence filtering."""
    vals = arr if mode == "max" else -arr
    n = len(vals)
    cand = [i for i in range(1, n - 1) if vals[i] >= vals[i - 1] and vals[i] > vals[i + 1]]
    if not cand:
        return []
    w = max(1, int(round(0.10 / max(hop_s, 1e-6))))
    order = sorted(cand, key=lambda i: vals[i], reverse=True)
    picked: list[int] = []
    out: list[dict] = []
    for i in order:
        if any(abs(times[i] - times[j]) < min_dist_s for j in picked):
            continue
        left = float(np.min(vals[max(0, i - w): i + 1]))
        right = float(np.min(vals[i: min(n, i + w + 1)]))
        prom = float(vals[i] - max(left, right))
        if prom < min_prom_db:
            continue
        picked.append(i)
        out.append({
            "time_s": round(float(times[i]), 3),
            "db": round(float(arr[i]), 2),
            "prominence_db": round(float(prom), 2),
        })
    return sorted(out, key=lambda d: d["time_s"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video")
    parser.add_argument("--out", required=True)
    parser.add_argument("--start", type=float, default=0.0)
    parser.add_argument("--end", type=float, default=None)
    parser.add_argument("--highpass", type=float, default=300.0, help="high-pass cutoff Hz (0 disables)")
    parser.add_argument("--lowpass", type=float, default=7000.0, help="low-pass cutoff Hz (0 disables)")
    parser.add_argument("--denoise", type=float, default=0.0, help="ffmpeg afftdn noise reduction dB (0 disables)")
    parser.add_argument("--noise-floor", type=float, default=-35.0, help="afftdn noise floor dB (-80..-20)")
    parser.add_argument("--filters", type=str, default=None, help="override ffmpeg -af filter chain")
    parser.add_argument("--sample-rate", type=int, default=48000)
    parser.add_argument("--envelope-ms", type=float, default=10.0)
    parser.add_argument("--smooth-ms", type=float, default=15.0)
    parser.add_argument("--peak-dist-s", type=float, default=0.05)
    parser.add_argument("--trough-dist-s", type=float, default=0.08)
    parser.add_argument("--prominence", type=float, default=4.0, help="minimum peak/trough prominence dB")
    args = parser.parse_args()

    video = Path(args.video)
    out = Path(args.out) / "audio_filtered"
    out.mkdir(parents=True, exist_ok=True)
    ffmpeg = require_bin("ffmpeg")
    info = probe_audio(video)
    duration = info["audio_duration_s"] or info["video_duration_s"]
    start = max(0.0, args.start)
    end = args.end if args.end is not None else (info["video_duration_s"] or duration)
    end = min(end, info["video_duration_s"] or end)
    window = max(0.05, end - start)

    parts: list[str] = []
    if args.highpass and args.highpass > 0:
        parts.append(f"highpass=f={args.highpass:g}")
    if args.lowpass and args.lowpass > 0:
        parts.append(f"lowpass=f={args.lowpass:g}")
    if args.denoise and args.denoise > 0:
        parts.append(f"afftdn=nr={args.denoise:g}:nf={args.noise_floor:g}:tn=1")
    filter_chain = args.filters.strip() if args.filters else ",".join(parts)
    if not filter_chain:
        filter_chain = "anull"

    wav_path = out / "filtered.wav"
    run_cmd([
        ffmpeg, "-y", "-v", "error",
        "-ss", f"{start:.3f}", "-t", f"{window:.3f}", "-i", str(video),
        "-vn", "-ac", "1", "-ar", str(args.sample_rate),
        "-af", filter_chain, "-c:a", "pcm_s16le", str(wav_path),
    ])

    waveform_png = out / "waveform.png"
    run_cmd([
        ffmpeg, "-y", "-v", "error", "-i", str(wav_path),
        "-filter_complex", "[0:a]aformat=channel_layouts=mono,showwavespic=s=1600x320:colors=0x38bdf8",
        "-frames:v", "1", str(waveform_png),
    ])
    spectrogram_png = out / "spectrogram.png"
    run_cmd([
        ffmpeg, "-y", "-v", "error", "-i", str(wav_path),
        "-lavfi", "showspectrumpic=s=1600x640:legend=1:scale=log:fscale=log:color=fiery",
        "-frames:v", "1", str(spectrogram_png),
    ])

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        n_channels = wf.getnchannels()
        raw = wf.readframes(wf.getnframes())
    samples = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels).mean(axis=1)
    if samples.size == 0:
        fail("filtered audio is empty")
    win = max(1, int(round(sr * args.envelope_ms / 1000.0)))
    hop = max(1, win // 2)
    if len(samples) < win:
        fail("audio shorter than one envelope window")
    sq = np.concatenate([[0.0], np.cumsum(samples * samples)])
    idx = np.arange(0, len(samples) - win + 1, hop)
    env = np.sqrt((sq[idx + win] - sq[idx]) / win + 1e-18)
    times = start + (idx + win / 2.0) / sr
    peak = float(env.max()) or 1.0
    db = 20.0 * np.log10(env / peak + 1e-9)
    hop_s = hop / sr
    smooth_frames = max(1, int(round((args.smooth_ms / 1000.0) / hop_s)))
    dbs = smooth_ma(db, smooth_frames)

    peak_times = find_extrema(dbs, times, hop_s, args.peak_dist_s, args.prominence, "max")
    trough_times = find_extrema(dbs, times, hop_s, args.trough_dist_s, args.prominence, "min")
    p5, p95 = np.percentile(dbs, [5, 95])
    warnings = []
    if float(p95 - p5) < 6.0:
        warnings.append("filtered envelope dynamic range < 6 dB; background noise may dominate and stroke breaks are unreliable")
    if abs((times[-1] - start) - window) > max(0.08, 0.05 * window):
        warnings.append("envelope time_range differs from requested window; check ffmpeg trim / audio stream duration")
    if abs(info["audio_duration_s"] - info["video_duration_s"]) > 0.15:
        warnings.append("audio and video stream durations differ by >0.15s (possible transcode/trim); verify sync before aligning")

    env_csv = out / "envelope.csv"
    np.savetxt(env_csv, np.column_stack([times, env, db]), delimiter=",", header="time_s,rms,db_rel_peak", comments="", fmt="%.6f")

    result = {
        "source": str(video.resolve()),
        "media": info,
        "window_s": [round(start, 3), round(end, 3)],
        "filter_chain": filter_chain,
        "sample_rate": sr,
        "envelope_ms": args.envelope_ms,
        "smooth_ms": args.smooth_ms,
        "time_range_s": [round(float(times[0]), 3), round(float(times[-1]), 3)],
        "dynamic_range_db": {"p5": round(float(p5), 2), "p95": round(float(p95), 2), "range": round(float(p95 - p5), 2)},
        "peak_times": peak_times,
        "trough_times": trough_times,
        "warnings": warnings,
        "outputs": {
            "filtered_wav": str(wav_path),
            "waveform_png": str(waveform_png),
            "spectrogram_png": str(spectrogram_png),
            "envelope_csv": str(env_csv),
        },
    }
    (out / "events.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
