from __future__ import annotations

from dataclasses import dataclass, field
from math import dist
from typing import Iterable, Union

TrackId = Union[int, str]
Point = tuple[float, float]


@dataclass
class StationaryEvent:
    track_id: TrackId
    start_time: float
    end_time: float
    start_frame: int
    end_frame: int
    start_footpoint: Point
    end_footpoint: Point
    median_height: float
    max_duration: float | None = None
    source_track_ids: tuple[TrackId, ...] = field(default_factory=tuple)

    @property
    def duration(self) -> float:
        return max(0.0, self.end_time - self.start_time)

    def as_dict(self) -> dict[str, object]:
        return {
            "track_id": self.track_id,
            "source_track_ids": self.source_track_ids or (self.track_id,),
            "start_time": self.start_time,
            "end_time": self.end_time,
            "duration": self.duration,
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "start_footpoint": self.start_footpoint,
            "end_footpoint": self.end_footpoint,
            "median_height": self.median_height,
        }


def merge_stationary_events(
    events: Iterable[StationaryEvent],
    *,
    max_gap_seconds: float,
    max_normalized_distance: float,
) -> list[StationaryEvent]:
    """Offline repair for short ID fragments that likely belong to one still person."""
    sorted_events = sorted(events, key=lambda event: (event.start_time, event.end_time))
    if not sorted_events:
        return []

    merged: list[StationaryEvent] = []
    current = sorted_events[0]

    for candidate in sorted_events[1:]:
        gap = candidate.start_time - current.end_time
        height = max((current.median_height + candidate.median_height) / 2.0, 1.0)
        normalized_distance = dist(current.end_footpoint, candidate.start_footpoint) / height

        if 0.0 <= gap <= max_gap_seconds and normalized_distance <= max_normalized_distance:
            current = StationaryEvent(
                track_id=f"{current.track_id}+{candidate.track_id}",
                start_time=current.start_time,
                end_time=candidate.end_time,
                start_frame=current.start_frame,
                end_frame=candidate.end_frame,
                start_footpoint=current.start_footpoint,
                end_footpoint=candidate.end_footpoint,
                median_height=height,
                max_duration=candidate.end_time - current.start_time,
                source_track_ids=(
                    *(current.source_track_ids or (current.track_id,)),
                    *(candidate.source_track_ids or (candidate.track_id,)),
                ),
            )
            continue

        merged.append(current)
        current = candidate

    merged.append(current)
    return sorted(merged, key=lambda event: event.duration, reverse=True)
