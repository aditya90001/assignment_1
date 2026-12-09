from typing import List, Set

import numpy as np

from calibration import BeltCalibration
from tracker import Track


class LineCounter:
    """
    Counts each tracked package exactly once when its calibrated centre
    crosses the virtual counting line in the forward (+x) direction.
    """

    def __init__(self, calibration: BeltCalibration) -> None:
        self.calibration = calibration
        # Counting line is perpendicular to belt travel at x = line_x_m
        self.line_x_m = float(np.mean(calibration.counting_line_world[:, 0]))
        self.total_count = 0
        self.counted_ids: Set[int] = set()

    def update(self, tracks: List[Track]) -> int:
        """Check active tracks for forward line crossings and return total count."""
        for trk in tracks:
            if trk.counted or trk.track_id in self.counted_ids:
                continue
            if len(trk.history) < 2:
                continue

            prev_px = trk.history[-2][1]
            curr_px = trk.history[-1][1]
            pts_m = self.calibration.image_to_world(
                np.array([prev_px, curr_px], dtype=np.float32)
            )
            prev_x_m = float(pts_m[0, 0])
            curr_x_m = float(pts_m[1, 0])

            # Forward crossing event only
            if prev_x_m < self.line_x_m <= curr_x_m:
                trk.counted = True
                self.counted_ids.add(trk.track_id)
                self.total_count += 1

        return self.total_count
