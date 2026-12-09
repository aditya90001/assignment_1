from collections import deque
from typing import Deque, Dict, Optional

import numpy as np

from calibration import BeltCalibration
from tracker import Track


class ObjectSpeedEstimator:
    """
    Estimates per-object speed in m/s from calibrated ground-plane positions
    over a rolling time window, with smoothing and low-confidence handling.
    """

    def __init__(
        self,
        calibration: BeltCalibration,
        min_history: int = 4,
        window_size: int = 8,
        smooth_window: int = 5,
        max_missed_for_conf: int = 2,
    ) -> None:
        self.calibration = calibration
        self.min_history = min_history
        self.window_size = window_size
        self.smooth_window = smooth_window
        self.max_missed_for_conf = max_missed_for_conf
        self._speed_history: Dict[int, Deque[float]] = {}

    def estimate(self, track: Track) -> Optional[float]:
        """
        Return smoothed speed in m/s for the given track, or None if
        the track is too short or currently occluded (low-confidence).
        """
        if len(track.history) < self.min_history or track.missed_frames > self.max_missed_for_conf:
            return None

        pts = list(track.history)[-self.window_size :]
        t1, c1 = pts[0]
        t2, c2 = pts[-1]
        dt = t2 - t1
        if dt <= 1e-4:
            return None

        world_pts = self.calibration.image_to_world(
            np.array([c1, c2], dtype=np.float32)
        )
        dx = float(world_pts[1, 0] - world_pts[0, 0])
        dy = float(world_pts[1, 1] - world_pts[0, 1])
        inst_speed = float(np.hypot(dx, dy) / dt)

        buf = self._speed_history.setdefault(
            track.track_id, deque(maxlen=self.smooth_window)
        )
        buf.append(inst_speed)
        return float(np.mean(buf))
