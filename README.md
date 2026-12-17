# video-reasoning-like-astra

An Agent Skill for turning local videos into inspectable evidence with `ffmpeg` and small Python helpers. It is built for text-only or image-capable models: frames, contact sheets, motion trails, pen pose, filtered audio events, spectrograms and optional local transcripts are extracted first, then the agent reasons over those evidence files with timestamps and explicit confidence.

The workflow targets the “pen-barrel only” video reasoning challenge (paper and nib out of frame, only the hand and pen barrel visible), and also works for general video scene/action/audio analysis.

## Demo

The GIFs below were generated from an experimental 3.77 s vertical clip (only the hand and black gel pen are visible; the paper and nib are outside the frame). They demonstrate evidence extraction, not a claimed transcription result.

![Pen mask, axis, and lower optical-flow anchor tracking](assets/demo-tracking.gif)

![Virtual nib trajectory and filtered audio envelope](assets/demo-trajectory-audio.gif)

- **Tracking demo**: green = tracked pen mask, blue = PCA pen axis, red dot = lower optical-flow anchor on the barrel label; `features alive` shows the number of tracked features.
- **Trajectory + audio demo**: the growing virtual nib path (`anchor + 0.6 * cap_len * axis`, baseline-detrended) is shown with the filtered audio envelope (`300–7000 Hz`, 10 ms RMS) and a synchronized playhead.

## What the skill does

- **Sample video evidence**: `probe`, timestamped contact sheets, full-resolution frames, ROI crops, motion-energy curves, long-exposure motion accumulation and temporal color trails.
- **Audio evidence**: basic waveform/spectrogram/envelope; a separate `audio_filter_events.py` extracts original-rate mono audio, applies high-pass/low-pass/FFT denoise filters, computes a time-checked RMS envelope, detects transient peaks/troughs, and warns about audio/video duration mismatch or noise-dominated output.
- **Pen pose and lower-anchor tracking**: `pen_pose_track.py` handles dark (grayscale threshold) or colored (HSV) pen masks, fits the pen axis with PCA, tracks a lower anchor near the nib with Lucas-Kanade optical flow, validates anchor alignment, and sweeps multiple virtual-nib lever ratios (`k`).
- **Structured pen-writing workflow**: `references/pen-writing.md` covers ROI cropping, burn-in overlays, sound-assisted stroke segmentation, baseline correction, multi-hypothesis checks, digit/letter inference rules, and honest confidence reporting.
- **Pitfalls and limits**: `references/evidence-and-pitfalls.md` records time-axis traps, transcode artifacts, anchor drift, perspective distortion, and blind-test lessons.

## Requirements

- `ffmpeg` and `ffprobe` on `PATH`
- Python 3 with `numpy`, `opencv-python`, and `Pillow`
- Optional: a local `whisper` or `whisper-ctranslate2` CLI for speech transcription (the scripts never install models automatically)

## Install

```bash
npx skills add Mng12345/video-reasoning-like-astra
```

Install globally if desired:

```bash
npx skills add Mng12345/video-reasoning-like-astra -g -y
```

## Quick start

```bash
SKILL_DIR="path/to/video-reasoning-like-astra"
VIDEO="path/to/video.mp4"
OUT="path/to/output"

# Metadata
python "$SKILL_DIR/scripts/video_reason.py" probe "$VIDEO" --out "$OUT"

# Overview contact sheet
python "$SKILL_DIR/scripts/video_reason.py" sheet "$VIDEO" --out "$OUT" \
  --start 0 --end 12 --interval 0.5 --cols 4 --tile-width 360 --name overview

# Filtered audio events (48 kHz mono, high/low-pass + optional FFT denoise)
python "$SKILL_DIR/scripts/audio_filter_events.py" "$VIDEO" --out "$OUT" \
  --start 0 --end 6 --highpass 300 --lowpass 7000 --denoise 24 --prominence 4

# Pen pose + lower optical-flow anchor + virtual-nib lever sweep
python "$SKILL_DIR/scripts/pen_pose_track.py" "$VIDEO" --out "$OUT" \
  --start 0 --end 6 --roi 0,640,720,640 \
  --method dark --gray-threshold 45 \
  --anchor-roi 0,1000,220,220 --k 0.4,0.6,0.8
```

Read [`SKILL.md`](SKILL.md) for the full workflow, and [`references/pen-writing.md`](references/pen-writing.md) / [`references/evidence-and-pitfalls.md`](references/evidence-and-pitfalls.md) for the pen-writing protocol and caveats.

## Pen-writing workflow at a glance

1. Probe metadata and check whether audio/video durations disagree.
2. Build an overview sheet; identify burn-in captions/progress bars and crop a working ROI.
3. Split setup / actual writing / put-down using motion energy, dense sheets, and filtered audio events.
4. Prefer a lower anchor near the hidden nib over the cap/tail centroid; validate the anchor lies on the pen axis and survives tracking.
5. Sweep virtual-nib lever ratios (`k`) and baseline/aspect assumptions; compare topology instead of trusting one rendering.
6. Use filtered audio peaks/troughs together with trajectory geometry to propose stroke/digit/word breaks.
7. Output ranked candidates with per-segment timestamps, evidence files, confidence (high/medium/low), and missing evidence; never present a common phrase/number prior as a fact.

## Validation notes

- In a 10-case blind test (9 controlled synthetic pen-barrel clips + 1 real public hidden-nib clip), top-1 exact match was **9/9 on synthetic cases** but **0/1 on the real public clip**; on the real clip the pipeline recovered writing intervals/word gaps but not the exact letters. Results are a reminder that clean synthetic geometry is optimistic for real hidden-nib footage.
- On the 3.77 s demo clip, the lower optical-flow anchor was tracked on **113/113 frames** with at least 53 live features, anchor projection ratio `0.766 ± 0.026` cap lengths, and perpendicular offset `0.006 ± 0.036` cap lengths.
- Audio on that clip had a 3.414 s audio stream vs 3.767 s video stream and a continuous noise floor; the filtering script correctly emits warnings, and the workflow reports that audio-only stroke segmentation is unreliable for that clip.

## Repository layout

```text
SKILL.md
scripts/
  video_reason.py
  audio_filter_events.py
  pen_tail_track.py
  pen_pose_track.py
references/
  pen-writing.md
  evidence-and-pitfalls.md
assets/
  demo-tracking.gif
  demo-trajectory-audio.gif
```

## Related tool

Convert PNG images to animated GIFs with GifMaster: [PNG to GIF](https://gif-master.com/en/tools/png-to-gif).
