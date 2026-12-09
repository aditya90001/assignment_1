import csv
import json
import time
from collections import defaultdict

import numpy as np

from belt_speed import BeltSpeedEstimator
from calibration import BeltCalibration
from counter import LineCounter
from detector import PackageDetector
from object_speed import ObjectSpeedEstimator
from scene_generator import VirtualConveyorCamera
from tracker import PackageTracker


def main() -> None:
    num_frames = 1000  # Full 40s cycle at 25 FPS covering all scenarios
    fps = 25.0
    dt = 1.0 / fps
    gt_path = "conveyor-counter/outputs/eval_ground_truth.csv"

    cam = VirtualConveyorCamera(width=960, height=540, fps=fps, gt_log_path=gt_path)
    cal = BeltCalibration.load("conveyor-counter/config/calibration.json")
    det = PackageDetector(cal.belt_polygon)
    trk = PackageTracker()
    cnt = LineCounter(cal)
    obj_spd = ObjectSpeedEstimator(cal)
    belt_spd = BeltSpeedEstimator(cal)

    pred_belt_speeds = []
    pred_obj_speeds = []
    scenario_belt_errs = defaultdict(list)
    stopped_belt_vals = []

    t0 = time.perf_counter()
    for i in range(num_frames):
        ret, frame = cam.read()
        if not ret or frame is None:
            break
        ts = i * dt
        detections = det.detect(frame)
        tracks = trk.update(detections, ts)
        cnt.update(tracks)
        b_spd, _ = belt_spd.estimate(frame, detections, dt)
        pred_belt_speeds.append(b_spd)

        frame_obj_spds = [
            s for t in tracks if t.missed_frames == 0 and (s := obj_spd.estimate(t)) is not None
        ]
        pred_obj_speeds.append(frame_obj_spds)

    elapsed = time.perf_counter() - t0
    achieved_fps = num_frames / elapsed if elapsed > 0 else 0.0
    cam.release()

    # Load ground truth
    gt_belt_speeds = []
    gt_scenarios = []
    gt_final_count = 0
    with open(gt_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt_belt_speeds.append(float(row["belt_speed_mps"]))
            gt_scenarios.append(row["scenario"])
            gt_final_count = int(row["gt_count"])

    belt_abs_pct_errs = []
    obj_abs_pct_errs = []
    for i in range(len(gt_belt_speeds)):
        gt_v = gt_belt_speeds[i]
        scen = gt_scenarios[i]
        pb = pred_belt_speeds[i]
        if gt_v > 0.15 and pb is not None:
            err = abs(pb - gt_v) / gt_v * 100.0
            belt_abs_pct_errs.append(err)
            scenario_belt_errs[scen].append(err)
        elif gt_v == 0.0 and pb is not None:
            stopped_belt_vals.append(pb)

        if gt_v > 0.15:
            for ov in pred_obj_speeds[i]:
                obj_abs_pct_errs.append(abs(ov - gt_v) / gt_v * 100.0)

    count_acc = (cnt.total_count / gt_final_count * 100.0) if gt_final_count > 0 else 0.0
    print(f"Frames: {num_frames} | Elapsed: {elapsed:.2f}s | Achieved FPS: {achieved_fps:.1f}")
    print(f"Counted: {cnt.total_count} / GT: {gt_final_count} | Counting Accuracy: {count_acc:.1f}%")
    print(f"Belt Speed Mean Abs % Error (moving): {np.mean(belt_abs_pct_errs):.2f}%")
    print(f"Belt Speed Stopped Mean: {np.mean(stopped_belt_vals):.4f} m/s (GT=0.0000)")
    print(f"Object Speed Mean Abs % Error (moving): {np.mean(obj_abs_pct_errs):.2f}%")


if __name__ == "__main__":
    main()
