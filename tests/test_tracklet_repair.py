from stationary_detection.events import StationaryEvent, merge_stationary_events


def event(track_id, start, end, foot_x, foot_y, height=100.0):
    return StationaryEvent(
        track_id=track_id,
        start_time=start,
        end_time=end,
        start_frame=int(start * 10),
        end_frame=int(end * 10),
        start_footpoint=(foot_x, foot_y),
        end_footpoint=(foot_x, foot_y),
        median_height=height,
        max_duration=end - start,
    )


def test_nearby_stationary_fragments_are_merged():
    events = [
        event(10, 1.0, 5.0, 300.0, 500.0),
        event(22, 5.6, 9.0, 304.0, 502.0),
    ]

    merged = merge_stationary_events(
        events,
        max_gap_seconds=1.0,
        max_normalized_distance=0.1,
    )

    assert len(merged) == 1
    assert merged[0].track_id == "10+22"
    assert merged[0].duration == 8.0


def test_far_stationary_fragments_are_not_merged():
    events = [
        event(10, 1.0, 5.0, 300.0, 500.0),
        event(22, 5.6, 9.0, 430.0, 500.0),
    ]

    merged = merge_stationary_events(
        events,
        max_gap_seconds=1.0,
        max_normalized_distance=0.1,
    )

    assert len(merged) == 2


def test_merged_events_are_sorted_by_duration():
    events = [
        event(1, 1.0, 2.0, 100.0, 500.0),
        event(2, 3.0, 9.0, 400.0, 500.0),
    ]

    merged = merge_stationary_events(
        events,
        max_gap_seconds=0.5,
        max_normalized_distance=0.1,
    )

    assert [item.track_id for item in merged] == [2, 1]
