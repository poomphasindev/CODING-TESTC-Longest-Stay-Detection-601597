from stationary_detection.stationary import StationaryConfig, StationaryDetector


def update(detector, track_id, ts, x, y, h=100.0, w=40.0):
    detector.update(
        track_id=track_id,
        bbox=(x, y, x + w, y + h),
        confidence=0.9,
        timestamp=ts,
        frame_index=int(ts * 10),
    )


def test_stationary_event_starts_after_hysteresis():
    detector = StationaryDetector(
        StationaryConfig(
            stationary_speed_threshold=0.04,
            moving_speed_threshold=0.12,
            min_stationary_seconds=1.0,
            velocity_window_seconds=0.5,
            ema_alpha=1.0,
        )
    )

    for i in range(16):
        update(detector, track_id=7, ts=i * 0.1, x=100.0, y=200.0)

    state = detector.tracks[7]
    assert state.state == "stationary"
    assert state.current_event is not None
    assert state.current_event.start_time == 0.1
    assert round(state.current_stationary_duration(1.5), 2) == 1.4


def test_stationary_event_ends_when_motion_exceeds_hysteresis():
    detector = StationaryDetector(
        StationaryConfig(
            stationary_speed_threshold=0.04,
            moving_speed_threshold=0.12,
            min_stationary_seconds=0.5,
            velocity_window_seconds=0.4,
            ema_alpha=1.0,
        )
    )

    for i in range(10):
        update(detector, track_id=1, ts=i * 0.1, x=50.0, y=100.0)
    update(detector, track_id=1, ts=1.0, x=95.0, y=100.0)

    events = detector.finalize(last_timestamp=1.0)
    assert len(events) == 1
    assert events[0].track_id == 1
    assert events[0].end_time == 1.0
    assert events[0].duration >= 0.8


def test_short_occlusion_keeps_stationary_state_alive():
    detector = StationaryDetector(
        StationaryConfig(
            stationary_speed_threshold=0.04,
            moving_speed_threshold=0.12,
            min_stationary_seconds=0.4,
            velocity_window_seconds=0.3,
            occlusion_gap_seconds=1.0,
            ema_alpha=1.0,
        )
    )

    for i in range(8):
        update(detector, track_id=3, ts=i * 0.1, x=300.0, y=250.0)

    detector.expire_missing_tracks(current_timestamp=1.2, active_track_ids=set())
    assert detector.tracks[3].state == "stationary"

    update(detector, track_id=3, ts=1.3, x=300.5, y=250.0)
    assert detector.tracks[3].state == "stationary"


def test_long_occlusion_finalizes_at_last_seen_time():
    detector = StationaryDetector(
        StationaryConfig(
            stationary_speed_threshold=0.04,
            moving_speed_threshold=0.12,
            min_stationary_seconds=0.4,
            velocity_window_seconds=0.3,
            occlusion_gap_seconds=0.5,
            ema_alpha=1.0,
        )
    )

    for i in range(8):
        update(detector, track_id=4, ts=i * 0.1, x=300.0, y=250.0)

    detector.expire_missing_tracks(current_timestamp=1.3, active_track_ids=set())
    events = detector.finalize(last_timestamp=1.3)

    assert len(events) == 1
    assert events[0].track_id == 4
    assert events[0].end_time == 0.7


def test_perspective_normalized_motion_uses_box_height():
    near = StationaryDetector.normalized_displacement(
        previous_point=(100.0, 100.0),
        current_point=(120.0, 100.0),
        height=400.0,
    )
    far = StationaryDetector.normalized_displacement(
        previous_point=(100.0, 100.0),
        current_point=(105.0, 100.0),
        height=100.0,
    )

    assert near == far
