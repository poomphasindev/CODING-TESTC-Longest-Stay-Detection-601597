# Short Idea Description

This solution treats "longest stay" as a video event problem rather than a
single-frame detection problem. It uses YOLO26n to detect people, ByteTrack to
preserve IDs across frames, and a deterministic state machine to measure each
person's longest continuous stationary interval.

Stationary time is measured from an EMA-smoothed bottom-center footpoint of
each tracked bounding box. The displacement is normalized by bounding-box
height, which makes the motion threshold less sensitive to perspective: a
foreground person and a background person are compared by relative movement,
not raw pixels.

The pipeline also includes a lightweight offline repair pass that merges short
stationary track fragments when a person is briefly occluded and reappears in
nearly the same place. This keeps the online path fast while improving the
final analytical result for crowded entrance scenes.

On the supplied test video, the system-estimated longest stationary interval
was `41.76s`, from `33.63s` to `75.40s`. The visual dataset and demo render are
not included in this repository in response to Connected Tech's privacy notice.

The design choice is deliberately practical for factory CCTV: avoid ReID by
default when uniforms look similar, keep the online path lightweight, and leave
the detector swappable for future YOLO26s, pose, CoreML, TensorRT, or OpenVINO
deployment tests.
