from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Iterable

import cv2
import numpy as np
import torch
from ultralytics import YOLO

from stationary_detection.events import StationaryEvent, TrackId, merge_stationary_events
from stationary_detection.stationary import BBox, StationaryConfig, StationaryDetector


@dataclass(frozen=True)
class PipelineConfig:
    input_video: Path
    output_video: Path = Path("results/entrance_stationary_result.mp4")
    summary_json: Path = Path("results/stationary_summary.json")
    model_path: str = "yolo26n.pt"
    tracker_config: Path = Path("bytetrack_stationary.yaml")
    device: str = "auto"
    imgsz: int = 960
    conf: float = 0.25
    iou: float = 0.50
    target_fps: float = 10.0
    roi: tuple[tuple[float, float], ...] = ((0.0, 0.30), (1.0, 0.30), (1.0, 1.0), (0.0, 1.0))
    repair_max_gap_seconds: float = 2.0
    repair_max_normalized_distance: float = 0.12
    max_frames: int | None = None


@dataclass
class FrameTrack:
    track_id: TrackId
    bbox: BBox
    confidence: float
    state: str
    stationary_duration: float
    normalized_speed: float | None


@dataclass
class FrameRecord:
    frame_index: int
    output_index: int
    timestamp: float
    tracks: list[FrameTrack]


def select_device(requested_device: str) -> str:
    if requested_device != "auto":
        return requested_device
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def parse_roi(value: str | None) -> tuple[tuple[float, float], ...]:
    if not value:
        return PipelineConfig(input_video=Path("unused")).roi
    points: list[tuple[float, float]] = []
    for chunk in value.split(";"):
        x_text, y_text = chunk.split(",", 1)
        points.append((float(x_text), float(y_text)))
    if len(points) < 3:
        raise ValueError("ROI must contain at least three x,y points")
    return tuple(points)


def scale_roi(roi: Iterable[tuple[float, float]], width: int, height: int) -> np.ndarray:
    return np.array([(int(x * width), int(y * height)) for x, y in roi], dtype=np.int32)


def point_in_polygon(point: tuple[float, float], polygon: np.ndarray) -> bool:
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def extract_result_tracks(result, roi_polygon: np.ndarray) -> list[tuple[TrackId, BBox, float]]:
    boxes = result.boxes
    if boxes is None or boxes.id is None:
        return []

    track_ids = boxes.id.cpu().numpy().astype(int)
    xyxy = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy() if boxes.conf is not None else np.ones(len(track_ids))

    tracks: list[tuple[TrackId, BBox, float]] = []
    for track_id, coords, confidence in zip(track_ids, xyxy, confidences):
        bbox = tuple(float(value) for value in coords[:4])
        footpoint = StationaryDetector.footpoint_from_bbox(bbox)
        if point_in_polygon(footpoint, roi_polygon):
            tracks.append((int(track_id), bbox, float(confidence)))
    return tracks


def collect_tracks(config: PipelineConfig) -> tuple[list[FrameRecord], list[StationaryEvent], dict[str, object]]:
    cap = cv2.VideoCapture(str(config.input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {config.input_video}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    source_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    source_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_stride = max(1, round(source_fps / config.target_fps))
    output_fps = source_fps / frame_stride
    roi_polygon = scale_roi(config.roi, source_width, source_height)

    device = select_device(config.device)
    model = YOLO(config.model_path)
    detector = StationaryDetector()
    records: list[FrameRecord] = []
    latencies: list[float] = []

    frame_index = -1
    output_index = 0
    started_at = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        if frame_index % frame_stride != 0:
            continue
        if config.max_frames is not None and output_index >= config.max_frames:
            break

        timestamp = frame_index / source_fps
        inference_started_at = time.perf_counter()
        result = model.track(
            frame,
            persist=True,
            classes=[0],
            conf=config.conf,
            iou=config.iou,
            imgsz=config.imgsz,
            tracker=str(config.tracker_config),
            device=device,
            verbose=False,
        )[0]
        latencies.append(time.perf_counter() - inference_started_at)

        active_track_ids: set[TrackId] = set()
        frame_tracks: list[FrameTrack] = []
        for track_id, bbox, confidence in extract_result_tracks(result, roi_polygon):
            active_track_ids.add(track_id)
            track_state = detector.update(
                track_id=track_id,
                bbox=bbox,
                confidence=confidence,
                timestamp=timestamp,
                frame_index=frame_index,
            )
            frame_tracks.append(
                FrameTrack(
                    track_id=track_id,
                    bbox=bbox,
                    confidence=confidence,
                    state=track_state.state,
                    stationary_duration=track_state.current_stationary_duration(timestamp),
                    normalized_speed=track_state.latest_norm_speed,
                )
            )

        detector.expire_missing_tracks(current_timestamp=timestamp, active_track_ids=active_track_ids)
        records.append(FrameRecord(frame_index, output_index, timestamp, frame_tracks))
        output_index += 1

    cap.release()
    last_timestamp = records[-1].timestamp if records else 0.0
    raw_events = detector.finalize(last_timestamp=last_timestamp)
    repaired_events = merge_stationary_events(
        raw_events,
        max_gap_seconds=config.repair_max_gap_seconds,
        max_normalized_distance=config.repair_max_normalized_distance,
    )

    elapsed = time.perf_counter() - started_at
    profile = {
        "device": device,
        "source_fps": source_fps,
        "source_frames": source_frames,
        "source_size": [source_width, source_height],
        "frame_stride": frame_stride,
        "output_fps": output_fps,
        "processed_frames": len(records),
        "elapsed_seconds": elapsed,
        "effective_processed_fps": len(records) / elapsed if elapsed > 0 else 0.0,
        "inference_latency_p50_ms": percentile_ms(latencies, 50),
        "inference_latency_p95_ms": percentile_ms(latencies, 95),
    }
    return records, repaired_events, profile


def percentile_ms(values: list[float], percentile: int) -> float | None:
    if not values:
        return None
    sorted_values = sorted(values)
    index = min(len(sorted_values) - 1, round((percentile / 100.0) * (len(sorted_values) - 1)))
    return round(sorted_values[index] * 1000.0, 3)


def event_source_ids(event: StationaryEvent | None) -> set[TrackId]:
    if event is None:
        return set()
    return set(event.source_track_ids or (event.track_id,))


def render_video(config: PipelineConfig, records: list[FrameRecord], events: list[StationaryEvent], profile: dict[str, object]) -> None:
    config.output_video.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(config.input_video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not reopen video: {config.input_video}")

    source_fps = float(profile["source_fps"])
    frame_stride = int(profile["frame_stride"])
    output_fps = float(profile["output_fps"])
    source_width, source_height = profile["source_size"]
    writer = cv2.VideoWriter(
        str(config.output_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps,
        (int(source_width), int(source_height)),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not create output video: {config.output_video}")

    records_by_frame = {record.frame_index: record for record in records}
    winner = events[0] if events else None
    winner_ids = event_source_ids(winner)
    roi_polygon = scale_roi(config.roi, int(source_width), int(source_height))

    frame_index = -1
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_index += 1
        if frame_index % frame_stride != 0:
            continue
        record = records_by_frame.get(frame_index)
        if record is None:
            continue
        draw_overlay(frame, record, winner, winner_ids, events, roi_polygon)
        writer.write(frame)

    cap.release()
    writer.release()


def draw_overlay(
    frame: np.ndarray,
    record: FrameRecord,
    winner: StationaryEvent | None,
    winner_ids: set[TrackId],
    events: list[StationaryEvent],
    roi_polygon: np.ndarray,
) -> None:
    cv2.polylines(frame, [roi_polygon], isClosed=True, color=(160, 160, 160), thickness=2)
    for track in record.tracks:
        x1, y1, x2, y2 = (int(value) for value in track.bbox)
        is_winner_track = (
            winner is not None
            and track.track_id in winner_ids
            and winner.start_time <= record.timestamp <= winner.end_time
        )
        is_stationary = track.state == "stationary"
        color = (0, 215, 255) if is_winner_track else (40, 210, 40) if is_stationary else (180, 180, 180)
        thickness = 4 if is_winner_track else 3 if is_stationary else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        if is_stationary or is_winner_track:
            label = f"ID {track.track_id} still {track.stationary_duration:.1f}s"
            draw_label(frame, label, (x1, max(24, y1 - 8)), color)

    top_text = f"t={record.timestamp:05.1f}s"
    if winner is not None:
        top_text += f" | winner {winner.track_id}: {winner.duration:.1f}s"
    if len(events) > 1:
        top_text += f" | runner-up {events[1].track_id}: {events[1].duration:.1f}s"
    draw_label(frame, top_text, (24, 36), (0, 215, 255) if winner else (220, 220, 220))


def draw_label(frame: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.68
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = origin
    cv2.rectangle(frame, (x - 4, y - text_height - 8), (x + text_width + 6, y + baseline + 4), (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), font, scale, color, thickness, cv2.LINE_AA)


def write_summary(config: PipelineConfig, events: list[StationaryEvent], profile: dict[str, object]) -> None:
    config.summary_json.parent.mkdir(parents=True, exist_ok=True)
    winner = events[0] if events else None
    payload = {
        "winner": winner.as_dict() if winner else None,
        "top_events": [event.as_dict() for event in events[:10]],
        "method": {
            "detector": config.model_path,
            "tracker": str(config.tracker_config),
            "measurement": "EMA-smoothed bottom-center footpoint displacement normalized by bounding-box height",
            "state_machine": asdict(StationaryConfig()),
            "offline_repair": {
                "max_gap_seconds": config.repair_max_gap_seconds,
                "max_normalized_distance": config.repair_max_normalized_distance,
            },
            "roi": config.roi,
        },
        "profile": profile,
    }
    config.summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def run_pipeline(config: PipelineConfig) -> dict[str, object]:
    records, events, profile = collect_tracks(config)
    render_video(config, records, events, profile)
    write_summary(config, events, profile)
    return {
        "events": events,
        "profile": profile,
        "output_video": str(config.output_video),
        "summary_json": str(config.summary_json),
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Detect the longest stationary person in a video.")
    parser.add_argument("--input", type=Path, default=Path("entrance.mov"))
    parser.add_argument("--output", type=Path, default=Path("results/entrance_stationary_result.mp4"))
    parser.add_argument("--summary", type=Path, default=Path("results/stationary_summary.json"))
    parser.add_argument("--model", default="yolo26n.pt")
    parser.add_argument("--tracker", type=Path, default=Path("bytetrack_stationary.yaml"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.50)
    parser.add_argument("--target-fps", type=float, default=10.0)
    parser.add_argument("--roi", default=None, help="Normalized polygon as x,y;x,y;... Defaults to lower 70 percent.")
    parser.add_argument("--max-frames", type=int, default=None, help="Smoke-test limit on sampled frames.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    result = run_pipeline(
        PipelineConfig(
            input_video=args.input,
            output_video=args.output,
            summary_json=args.summary,
            model_path=args.model,
            tracker_config=args.tracker,
            device=args.device,
            imgsz=args.imgsz,
            conf=args.conf,
            iou=args.iou,
            target_fps=args.target_fps,
            roi=parse_roi(args.roi),
            max_frames=args.max_frames,
        )
    )
    events = result["events"]
    if events:
        winner = events[0]
        print(f"Winner: track {winner.track_id} stationary for {winner.duration:.2f}s")
        print(f"Interval: {winner.start_time:.2f}s -> {winner.end_time:.2f}s")
    else:
        print("No stationary event found.")
    print(f"Output video: {result['output_video']}")
    print(f"Summary JSON: {result['summary_json']}")


if __name__ == "__main__":
    main()
