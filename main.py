import argparse
import os
import time
import cv2

from belt_speed import BeltSpeedEstimator
from calibration import BeltCalibration, build_default_calibration
from counter import LineCounter
from detector import PackageDetector
from object_speed import ObjectSpeedEstimator
from scene_generator import VirtualConveyorCamera
from tracker import PackageTracker


def draw_overlays(
    frame,
    calibration: BeltCalibration,
    tracks,
    obj_speed_est: ObjectSpeedEstimator,
    total_count: int,
    belt_speed: float | None,
    belt_status: str,
    live_fps: float,
) -> None:
    # Draw belt-texture ROI (subtle cyan) and virtual counting line (yellow)
    cv2.polylines(frame, [calibration.belt_texture_roi], True, (200, 180, 40), 1, cv2.LINE_AA)
    p1 = tuple(calibration.counting_line_img[0])
    p2 = tuple(calibration.counting_line_img[1])
    cv2.line(frame, p1, p2, (0, 230, 255), 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "COUNT LINE",
        (p1[0] + 6, max(20, p1[1] - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 230, 255),
        1,
        cv2.LINE_AA,
    )

    # Draw tracked packages, IDs, and per-object speeds
    for trk in tracks:
        if trk.missed_frames > 0:
            continue
        x, y, w, h = trk.bbox
        color = (60, 220, 100) if trk.counted else (255, 180, 50)
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.circle(frame, trk.center, 4, (0, 0, 255), -1)

        spd = obj_speed_est.estimate(trk)
        spd_txt = f"{spd:.2f} m/s" if spd is not None else "low-conf"
        label = f"ID {trk.track_id} | {spd_txt}"
        cv2.putText(
            frame,
            label,
            (x, max(18, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

    # Top-left HUD panel
    cv2.rectangle(frame, (12, 10), (370, 118), (20, 22, 26), -1)
    cv2.rectangle(frame, (12, 10), (370, 118), (90, 95, 105), 1)

    belt_txt = f"{belt_speed:.2f} m/s" if belt_speed is not None else "LOW_CONF"
    status_color = (
        (60, 220, 100)
        if belt_status == "MOVING"
        else ((0, 210, 255) if belt_status == "SLOW" else (70, 80, 240))
    )

    cv2.putText(
        frame,
        f"Objects Passed: {total_count}",
        (24, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Belt Speed: {belt_txt}",
        (24, 68),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (220, 230, 240),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Belt Status: {belt_status}",
        (24, 96),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        status_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"FPS: {live_fps:.1f}",
        (frame.shape[1] - 130, 34),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-Time Conveyor Counter & Speed Estimator")
    parser.add_argument("--width", type=int, default=960, help="Frame width")
    parser.add_argument("--height", type=int, default=540, help="Frame height")
    parser.add_argument("--fps", type=float, default=25.0, help="Camera FPS")
    parser.add_argument("--source", type=str, default="virtual", help="'virtual', camera index, or video path")
    parser.add_argument("--calib", type=str, default="conveyor-counter/config/calibration.json", help="Calibration JSON")
    parser.add_argument("--out-video", type=str, default="conveyor-counter/outputs/demo_cctv.mp4", help="Output MP4 path")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = run until Q)")
    parser.add_argument("--headless", action="store_true", help="Run without GUI window")
    args = parser.parse_args()

    if os.path.exists(args.calib):
        calibration = BeltCalibration.load(args.calib)
    else:
        calibration = build_default_calibration(width=args.width, height=args.height)
        calibration.save(args.calib)

    if args.source == "virtual":
        cap = VirtualConveyorCamera(
            width=args.width,
            height=args.height,
            fps=args.fps,
            gt_log_path="conveyor-counter/outputs/ground_truth.csv",
        )
    else:
        src = int(args.source) if args.source.isdigit() else args.source
        cap = cv2.VideoCapture(src)

    detector = PackageDetector(calibration.belt_polygon)
    tracker = PackageTracker()
    counter = LineCounter(calibration)
    obj_speed_est = ObjectSpeedEstimator(calibration)
    belt_speed_est = BeltSpeedEstimator(calibration)

    os.makedirs(os.path.dirname(args.out_video) or ".", exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(args.out_video, fourcc, args.fps, (args.width, args.height))

    window_name = "Guardex AI - Conveyor Counter & Speed Estimator"
    frame_count = 0
    dt = 1.0 / args.fps
    start_time = time.perf_counter()

    try:
        while True:
            ret, frame = cap.read()
            if not ret or frame is None:
                break

            timestamp_s = frame_count * dt
            detections = detector.detect(frame)
            tracks = tracker.update(detections, timestamp_s)
            total_count = counter.update(tracks)
            belt_speed, belt_status = belt_speed_est.estimate(frame, detections, dt)

            frame_count += 1
            elapsed = time.perf_counter() - start_time
            live_fps = frame_count / elapsed if elapsed > 0 else 0.0

            draw_overlays(
                frame,
                calibration,
                tracks,
                obj_speed_est,
                total_count,
                belt_speed,
                belt_status,
                live_fps,
            )
            writer.write(frame)

            if not args.headless:
                cv2.imshow(window_name, frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    break

            if args.max_frames > 0 and frame_count >= args.max_frames:
                break
    finally:
        cap.release()
        writer.release()
        if not args.headless:
            cv2.destroyAllWindows()

    total_time = time.perf_counter() - start_time
    avg_fps = frame_count / total_time if total_time > 0 else 0.0
    print(
        f"Done: {frame_count} frames in {total_time:.2f}s ({avg_fps:.1f} FPS) | "
        f"Total Counted: {counter.total_count} | Video: {args.out_video}"
    )


if __name__ == "__main__":
    main()
