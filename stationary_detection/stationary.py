from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from math import dist
from statistics import median
from typing import Deque, Iterable

from stationary_detection.events import Point, StationaryEvent, TrackId

BBox = tuple[float, float, float, float]


@dataclass(frozen=True)
class StationaryConfig:
    stationary_speed_threshold: float = 0.08
    moving_speed_threshold: float = 0.18
    min_stationary_seconds: float = 1.2
    velocity_window_seconds: float = 0.8
    occlusion_gap_seconds: float = 2.0
    ema_alpha: float = 0.25
    min_box_height: float = 20.0

    def __post_init__(self) -> None:
        if self.stationary_speed_threshold >= self.moving_speed_threshold:
            raise ValueError("stationary_speed_threshold must be smaller than moving_speed_threshold")
        if not 0.0 < self.ema_alpha <= 1.0:
            raise ValueError("ema_alpha must be in the range (0, 1]")


@dataclass
class MotionSample:
    timestamp: float
    frame_index: int
    footpoint: Point
    height: float


@dataclass
class TrackState:
    track_id: TrackId
    state: str = "moving"
    candidate_since: float | None = None
    candidate_frame: int | None = None
    candidate_footpoint: Point | None = None
    current_event: StationaryEvent | None = None
    events: list[StationaryEvent] = field(default_factory=list)
    samples: Deque[MotionSample] = field(default_factory=deque)
    heights: Deque[float] = field(default_factory=lambda: deque(maxlen=60))
    ema_footpoint: Point | None = None
    last_seen_time: float | None = None
    last_seen_frame: int | None = None
    last_confidence: float = 0.0
    latest_norm_speed: float | None = None

    def current_stationary_duration(self, timestamp: float) -> float:
        if self.current_event is None:
            return 0.0
        return max(0.0, timestamp - self.current_event.start_time)


class StationaryDetector:
    """State machine for longest continuous stationary-person detection."""

    def __init__(self, config: StationaryConfig | None = None) -> None:
        self.config = config or StationaryConfig()
        self.tracks: dict[TrackId, TrackState] = {}

    @staticmethod
    def footpoint_from_bbox(bbox: BBox) -> Point:
        x1, _, x2, y2 = bbox
        return ((x1 + x2) / 2.0, y2)

    @staticmethod
    def bbox_height(bbox: BBox) -> float:
        _, y1, _, y2 = bbox
        return max(1.0, y2 - y1)

    @staticmethod
    def normalized_displacement(previous_point: Point, current_point: Point, height: float) -> float:
        return dist(previous_point, current_point) / max(height, 1.0)

    def update(
        self,
        *,
        track_id: TrackId,
        bbox: BBox,
        confidence: float,
        timestamp: float,
        frame_index: int,
    ) -> TrackState:
        timestamp = round(float(timestamp), 6)
        state = self.tracks.setdefault(track_id, TrackState(track_id=track_id))
        height = self.bbox_height(bbox)
        if height < self.config.min_box_height:
            return state

        raw_footpoint = self.footpoint_from_bbox(bbox)
        if state.ema_footpoint is None:
            ema_footpoint = raw_footpoint
        else:
            alpha = self.config.ema_alpha
            ema_footpoint = (
                alpha * raw_footpoint[0] + (1.0 - alpha) * state.ema_footpoint[0],
                alpha * raw_footpoint[1] + (1.0 - alpha) * state.ema_footpoint[1],
            )

        state.ema_footpoint = ema_footpoint
        state.last_seen_time = timestamp
        state.last_seen_frame = frame_index
        state.last_confidence = confidence
        state.heights.append(height)

        state.samples.append(MotionSample(timestamp, frame_index, ema_footpoint, height))
        self._trim_samples(state, timestamp)
        norm_speed = self._normalized_speed(state)
        state.latest_norm_speed = norm_speed

        if norm_speed is not None:
            self._advance_state(state, timestamp=timestamp, frame_index=frame_index)

        if state.current_event is not None:
            self._extend_current_event(state, timestamp=timestamp, frame_index=frame_index)

        return state

    def expire_missing_tracks(self, *, current_timestamp: float, active_track_ids: Iterable[TrackId]) -> None:
        active = set(active_track_ids)
        for state in self.tracks.values():
            if state.track_id in active or state.last_seen_time is None:
                continue
            if current_timestamp - state.last_seen_time > self.config.occlusion_gap_seconds:
                self._finalize_current_event(state, end_time=state.last_seen_time, end_frame=state.last_seen_frame)
                state.state = "exited"
                state.candidate_since = None
                state.candidate_frame = None
                state.candidate_footpoint = None

    def finalize(self, *, last_timestamp: float) -> list[StationaryEvent]:
        for state in self.tracks.values():
            if state.current_event is not None:
                end_time = state.last_seen_time if state.last_seen_time is not None else last_timestamp
                self._finalize_current_event(state, end_time=end_time, end_frame=state.last_seen_frame)
        return sorted(
            (event for state in self.tracks.values() for event in state.events),
            key=lambda event: event.duration,
            reverse=True,
        )

    def _trim_samples(self, state: TrackState, timestamp: float) -> None:
        while len(state.samples) > 1 and timestamp - state.samples[0].timestamp > self.config.velocity_window_seconds:
            state.samples.popleft()

    def _normalized_speed(self, state: TrackState) -> float | None:
        if len(state.samples) < 2:
            return None
        first = state.samples[0]
        last = state.samples[-1]
        elapsed = last.timestamp - first.timestamp
        if elapsed <= 0.0:
            return None
        height = median(sample.height for sample in state.samples)
        return self.normalized_displacement(first.footpoint, last.footpoint, height) / elapsed

    def _advance_state(self, state: TrackState, *, timestamp: float, frame_index: int) -> None:
        assert state.latest_norm_speed is not None
        speed = state.latest_norm_speed

        if speed <= self.config.stationary_speed_threshold:
            if state.state in {"moving", "exited"}:
                state.state = "potential_stationary"
                state.candidate_since = timestamp
                state.candidate_frame = frame_index
                state.candidate_footpoint = state.ema_footpoint
            elif state.state == "potential_stationary":
                assert state.candidate_since is not None
                if timestamp - state.candidate_since >= self.config.min_stationary_seconds:
                    self._start_current_event(state, timestamp=timestamp, frame_index=frame_index)
            return

        if speed >= self.config.moving_speed_threshold:
            self._finalize_current_event(state, end_time=timestamp, end_frame=frame_index)
            state.state = "moving"
            state.candidate_since = None
            state.candidate_frame = None
            state.candidate_footpoint = None

    def _start_current_event(self, state: TrackState, *, timestamp: float, frame_index: int) -> None:
        if state.current_event is not None:
            return
        start_time = state.candidate_since if state.candidate_since is not None else timestamp
        start_frame = state.candidate_frame if state.candidate_frame is not None else frame_index
        start_footpoint = state.candidate_footpoint if state.candidate_footpoint is not None else state.ema_footpoint
        if start_footpoint is None:
            return
        state.current_event = StationaryEvent(
            track_id=state.track_id,
            start_time=start_time,
            end_time=timestamp,
            start_frame=start_frame,
            end_frame=frame_index,
            start_footpoint=start_footpoint,
            end_footpoint=state.ema_footpoint or start_footpoint,
            median_height=median(state.heights) if state.heights else 1.0,
            max_duration=timestamp - start_time,
            source_track_ids=(state.track_id,),
        )
        state.state = "stationary"

    def _extend_current_event(self, state: TrackState, *, timestamp: float, frame_index: int) -> None:
        assert state.current_event is not None
        state.current_event.end_time = timestamp
        state.current_event.end_frame = frame_index
        if state.ema_footpoint is not None:
            state.current_event.end_footpoint = state.ema_footpoint
        if state.heights:
            state.current_event.median_height = median(state.heights)
        state.current_event.max_duration = state.current_event.duration

    def _finalize_current_event(
        self,
        state: TrackState,
        *,
        end_time: float | None,
        end_frame: int | None,
    ) -> None:
        if state.current_event is None:
            return
        if end_time is not None:
            state.current_event.end_time = end_time
        if end_frame is not None:
            state.current_event.end_frame = end_frame
        if state.current_event.duration > 0.0:
            state.events.append(state.current_event)
        state.current_event = None
