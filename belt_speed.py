from collections import deque
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from calibration import BeltCalibration
from detector import Detection


class BeltSpeedEstimator:
    """
    Independently estimates conveyor-belt speed in m/s using Lucas-Kanade
    sparse optical flow on the exposed belt texture (with package bounding
    boxes masked out).
    """

    def __init__(
        self,
        calibration: BeltCalibration,
        min_features: int = 12,
        max_corners: int = 160,
        deadband_mps: float = 0.03,
        smooth_window: int = 5,
        box_pad_px: int = 6,
    ) -> None:
        self.calibration = calibration
        self.min_features = min_features
        self.max_corners = max_corners
        self.deadband_mps = deadband_mps
        self.box_pad_px = box_pad_px

        self._prev_gray: Optional[np.ndarray] = None
        self._speed_buf: Deque[float] = deque(maxlen=smooth_window)
        self._lk_params = dict(
            winSize=(15, 15),
            maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03),
        )

    def _build_belt_only_mask(
        self, shape: Tuple[int, int], detections: List[Detection]
    ) -> np.ndarray:
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, self.calibration.belt_texture_roi, 255)
        h, w = shape
        for det in detections:
            x, y, bw, bh = det.bbox
            x1 = max(0, x - self.box_pad_px)
            y1 = max(0, y - self.box_pad_px)
            x2 = min(w, x + bw + self.box_pad_px)
            y2 = min(h, y + bh + self.box_pad_px)
            cv2.rectangle(mask, (x1, y1), (x2, y2), 0, -1)
        return mask

    def estimate(
        self, frame: np.ndarray, detections: List[Detection], dt: float
    ) -> Tuple[Optional[float], str]:
        """
        Return (belt_speed_mps, status_str).
        status_str is one of: 'MOVING', 'SLOW', 'STOPPED', 'LOW_CONF'.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self._prev_gray is None or dt <= 1e-4:
            self._prev_gray = gray
            return None, "LOW_CONF"

        belt_mask = self._build_belt_only_mask(gray.shape, detections)
        p0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            mask=belt_mask,
            maxCorners=self.max_corners,
            qualityLevel=0.02,
            minDistance=10,
            blockSize=7,
        )

        if p0 is None or len(p0) < self.min_features:
            self._prev_gray = gray
            return None, "LOW_CONF"

        p1, st, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray, gray, p0, None, **self._lk_params
        )
        self._prev_gray = gray

        if p1 is None or st is None:
            return None, "LOW_CONF"

        valid = st.reshape(-1) == 1
        pts0 = p0.reshape(-1, 2)[valid]
        pts1 = p1.reshape(-1, 2)[valid]

        if len(pts0) < self.min_features:
            return None, "LOW_CONF"

        # Convert image displacements to calibrated ground-plane metres
        w0 = self.calibration.image_to_world(pts0)
        w1 = self.calibration.image_to_world(pts1)
        disp_m = np.hypot(w1[:, 0] - w0[:, 0], w1[:, 1] - w0[:, 1])

        # Reject outlier vectors using MAD around the median
        med = float(np.median(disp_m))
        mad = float(np.median(np.abs(disp_m - med)))
        if mad > 1e-6:
            inliers = disp_m[np.abs(disp_m - med) <= 2.5 * mad]
        else:
            inliers = disp_m

        if len(inliers) < self.min_features:
            return None, "LOW_CONF"

        inst_speed = float(np.median(inliers) / dt)
        self._speed_buf.append(inst_speed)
        smoothed = float(np.median(self._speed_buf))

        if smoothed < self.deadband_mps:
            return 0.0, "STOPPED"
        elif smoothed < 0.25:
            return smoothed, "SLOW"
        else:
            return smoothed, "MOVING"
