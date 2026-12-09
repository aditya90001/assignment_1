from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]  # (x, y, w, h)
    center: Tuple[int, int]          # (cx, cy)
    area: float


class PackageDetector:
    """
    Detects packages inside the calibrated belt polygon using HSV colour segmentation,
    morphological cleanup, contour filtering, and distance-transform + watershed
    separation for touching packages.
    """

    def __init__(
        self,
        belt_polygon: np.ndarray,
        min_area: int = 450,
        max_area: int = 35000,
        min_dim: int = 18,
        min_aspect: float = 0.35,
        max_aspect: float = 2.8,
        split_area_threshold: int = 4200,
    ) -> None:
        self.belt_polygon = np.asarray(belt_polygon, dtype=np.int32)
        self.min_area = min_area
        self.max_area = max_area
        self.min_dim = min_dim
        self.min_aspect = min_aspect
        self.max_aspect = max_aspect
        self.split_area_threshold = split_area_threshold
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _valid_box(self, x: int, y: int, w: int, h: int, area: float) -> bool:
        if area < self.min_area or area > self.max_area:
            return False
        if w < self.min_dim or h < self.min_dim:
            return False
        aspect = w / float(h)
        return self.min_aspect <= aspect <= self.max_aspect

    def _split_touching_watershed(
        self, fg_mask: np.ndarray, x: int, y: int, w: int, h: int
    ) -> List[Detection]:
        """Separate merged touching packages in a local ROI using distance transform + watershed."""
        roi = fg_mask[y : y + h, x : x + w]
        dist = cv2.distanceTransform(roi, cv2.DIST_L2, 5)
        max_dist = float(dist.max())
        if max_dist <= 0:
            return []

        _, sure_fg = cv2.threshold(dist, 0.55 * max_dist, 255, cv2.THRESH_BINARY)
        sure_fg = sure_fg.astype(np.uint8)
        sure_bg = cv2.dilate(roi, self._kernel, iterations=2)
        unknown = cv2.subtract(sure_bg, sure_fg)

        num_labels, markers = cv2.connectedComponents(sure_fg)
        if num_labels <= 2:
            # Only 1 foreground component found; return as single detection
            return [Detection(bbox=(x, y, w, h), center=(x + w // 2, y + h // 2), area=float(cv2.countNonZero(roi)))]

        markers = markers + 1
        markers[unknown == 255] = 0
        roi_bgr = cv2.cvtColor(roi, cv2.COLOR_GRAY2BGR)
        markers = cv2.watershed(roi_bgr, markers)

        results: List[Detection] = []
        for label_id in range(2, num_labels + 1):
            comp_mask = np.where(markers == label_id, 255, 0).astype(np.uint8)
            cnts, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for c in cnts:
                area = cv2.contourArea(c)
                bx, by, bw, bh = cv2.boundingRect(c)
                if self._valid_box(x + bx, y + by, bw, bh, area):
                    results.append(
                        Detection(
                            bbox=(x + bx, y + by, bw, bh),
                            center=(x + bx + bw // 2, y + by + bh // 2),
                            area=float(area),
                        )
                    )
        return results

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """Detect packages in a BGR frame and return a list of Detection objects."""
        belt_mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(belt_mask, self.belt_polygon, 255)

        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        # Coloured packages have higher saturation than the neutral grey belt
        fg_mask = cv2.inRange(hsv, (0, 55, 40), (180, 255, 255))
        fg_mask = cv2.bitwise_and(fg_mask, belt_mask)

        # Morphological cleanup
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, self._kernel, iterations=1)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, self._kernel, iterations=2)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        detections: List[Detection] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            x, y, w, h = cv2.boundingRect(cnt)
            if area < self.min_area or area > self.max_area:
                continue

            # Attempt watershed split if contour is large or elongated (likely touching packages)
            if area > self.split_area_threshold or (h > 0 and (w / float(h)) > 1.85):
                split_dets = self._split_touching_watershed(fg_mask, x, y, w, h)
                if split_dets:
                    detections.extend(split_dets)
                    continue

            if self._valid_box(x, y, w, h, area):
                detections.append(
                    Detection(
                        bbox=(x, y, w, h),
                        center=(x + w // 2, y + h // 2),
                        area=float(area),
                    )
                )

        return detections
