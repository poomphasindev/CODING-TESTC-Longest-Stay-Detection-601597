# Longest Stationary Person Detection

Detect the person who remains stationary for the longest continuous duration in
an authorized local input video, then export an event summary and optional local
debug render.

## Privacy Update

Per Connected Tech's latest privacy notice, this repository intentionally does
not include the original dataset video, demo video, extracted frames, or any
media derived from the dataset. The code is provided so the evaluator can run
the pipeline against the authorized internal video in their own environment.

## Result

For the supplied video, the system reports:

- Winner: track `146`
- Stationary interval: `33.63s -> 75.40s`
- Stationary duration: `41.76s`
- JSON summary: `results/stationary_summary.json`

The reported duration is kept as a text/JSON result only. No visual media from
the dataset is included.

## Method

The system uses:

- `YOLO26n` for person detection.
- `ByteTrack` for spatial-temporal multi-object tracking.
- EMA-smoothed bottom-center footpoints as the person's ground contact proxy.
- Height-normalized displacement to reduce perspective bias.
- A hysteresis state machine to avoid flickering between moving and stationary.
- Offline tracklet repair to merge short stationary fragments after occlusion.

This is intentionally video analytics logic on top of detection, not just a
detector demo. ReID is not used by default because the sample scene contains
people wearing visually similar blue shirts, where appearance embeddings can
cause ID swaps.

## Files

- `run_stationary_detection.py` - CLI entry point.
- `stationary_detection/pipeline.py` - video processing, YOLO/ByteTrack integration, rendering, and summary export.
- `stationary_detection/stationary.py` - stationary event state machine.
- `stationary_detection/events.py` - event serialization and offline tracklet repair.
- `bytetrack_stationary.yaml` - ByteTrack config tuned for sampled CCTV processing.
- `IDEA.md` - short idea description for submission.
- `results/stationary_summary.json` - machine-readable output.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

On Apple Silicon, the pipeline selects `mps` automatically when PyTorch reports
that MPS is available. It falls back to CUDA or CPU otherwise.

## Run

```bash
.venv/bin/python run_stationary_detection.py \
  --input /path/to/authorized_video.mov \
  --output results/local_debug_result.mp4 \
  --summary results/stationary_summary.json \
  --target-fps 10 \
  --imgsz 960
```

`results/local_debug_result.mp4` is for local inspection only and should not be
published or committed.

For a quick smoke test:

```bash
.venv/bin/python run_stationary_detection.py \
  --input /path/to/authorized_video.mov \
  --output results/local_smoke_result.mp4 \
  --summary results/smoke_summary.json \
  --target-fps 5 \
  --imgsz 640 \
  --max-frames 12
```

## Output

The command prints:

- winner track ID
- stationary interval start/end timestamps
- stationary duration
- output video path
- summary JSON path

The JSON summary contains the top stationary events, method configuration,
offline repair settings, and runtime profile including processed FPS and
latency percentiles.

The submitted run used Apple Silicon MPS and processed the sampled 1080p video
at about `24` processed FPS after loading the model.

## Configuration Notes

Default ROI is the lower 70 percent of the frame, used as a broad footpoint
gate for the traversable entrance area. A custom ROI can be supplied as a
normalized polygon:

```bash
--roi "0.05,0.35;0.95,0.35;1.0,1.0;0.0,1.0"
```

The state machine defaults are in `StationaryConfig`:

- `stationary_speed_threshold=0.08`
- `moving_speed_threshold=0.18`
- `min_stationary_seconds=1.2`
- `velocity_window_seconds=0.8`
- `occlusion_gap_seconds=2.0`
- `ema_alpha=0.25`

These values are deliberately conservative for a short coding-test video. For
a production pilot, tune them using a small set of manually annotated dwell
events per camera.

## Validation

```bash
.venv/bin/python -m pytest -q
```

The tests cover the stationary state machine, hysteresis behavior, occlusion
gap handling, perspective-normalized movement, and offline tracklet repair.

## Limitations

- Track IDs can still switch during dense full-body occlusion.
- The ROI is manually configured rather than learned from camera calibration.
- Height-normalized displacement approximates perspective correction but is not
  a full ground-plane homography.
- The output video omits audio.
- Ultralytics is AGPL-3.0 by default; closed-source commercial deployment needs
  appropriate licensing.

## Production Notes

This stack is intentionally small enough for factory video analytics rather
than a one-off offline demo. The detector can be exported to CoreML for Apple
devices, TensorRT for NVIDIA edge boxes, or ONNX/OpenVINO for CPU deployments.
For a real Connected Tech-style pilot, I would add camera-specific ROI setup,
manual annotation for the top dwell events, and a small active-learning loop
that saves low-confidence detections and track-fragmentation cases for later
fine-tuning.
