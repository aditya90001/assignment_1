import json
import os
from typing import Tuple

import cv2
import numpy as np


class BeltCalibration:
    """Maps 2D image coordinates (pixels) to 2D conveyor ground-plane coordinates (metres)."""

    def __init__(
        self,
        image_points: np.ndarray,
        world_points: np.ndarray,
        belt_polygon: np.ndarray,
        belt_texture_roi: np.ndarray,
        counting_line_world: np.ndarray,
    ) -> None:
        self.image_points = np.asarray(image_points, dtype=np.float32)
        self.world_points = np.asarray(world_points, dtype=np.float32)
        self.belt_polygon = np.asarray(belt_polygon, dtype=np.int32)
        self.belt_texture_roi = np.asarray(belt_texture_roi, dtype=np.int32)
        self.counting_line_world = np.asarray(counting_line_world, dtype=np.float32)

        self.H_img_to_world, _ = cv2.findHomography(self.image_points, self.world_points)
        self.H_world_to_img, _ = cv2.findHomography(self.world_points, self.image_points)
        self.counting_line_img = self.world_to_image(self.counting_line_world).astype(np.int32)

    def image_to_world(self, pts_px: np.ndarray) -> np.ndarray:
        """Transform Nx2 pixel coordinates to Nx2 ground-plane coordinates in metres."""
        pts = np.asarray(pts_px, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H_img_to_world)
        return transformed.reshape(-1, 2)

    def world_to_image(self, pts_m: np.ndarray) -> np.ndarray:
        """Transform Nx2 ground-plane coordinates (metres) to Nx2 pixel coordinates."""
        pts = np.asarray(pts_m, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H_world_to_img)
        return transformed.reshape(-1, 2)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "image_points_px": self.image_points.tolist(),
            "world_points_m": self.world_points.tolist(),
            "belt_polygon_px": self.belt_polygon.tolist(),
            "belt_texture_roi_px": self.belt_texture_roi.tolist(),
            "counting_line_world_m": self.counting_line_world.tolist(),
            "counting_line_img_px": self.counting_line_img.tolist(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def load(cls, path: str) -> "BeltCalibration":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(
            image_points=np.array(data["image_points_px"], dtype=np.float32),
            world_points=np.array(data["world_points_m"], dtype=np.float32),
            belt_polygon=np.array(data["belt_polygon_px"], dtype=np.int32),
            belt_texture_roi=np.array(data["belt_texture_roi_px"], dtype=np.int32),
            counting_line_world=np.array(data["counting_line_world_m"], dtype=np.float32),
        )


def build_default_calibration(
    width: int = 960,
    height: int = 540,
    belt_length_m: float = 4.0,
    belt_width_m: float = 1.2,
    counting_line_m: float = 2.4,
) -> BeltCalibration:
    """Create calibration matching VirtualConveyorCamera's known belt geometry."""
    image_points = np.array(
        [
            [int(width * 0.08), int(height * 0.34)],  # top-left
            [int(width * 0.94), int(height * 0.28)],  # top-right
            [int(width * 0.96), int(height * 0.78)],  # bottom-right
            [int(width * 0.04), int(height * 0.86)],  # bottom-left
        ],
        dtype=np.float32,
    )
    world_points = np.array(
        [
            [0.0, 0.0],
            [belt_length_m, 0.0],
            [belt_length_m, belt_width_m],
            [0.0, belt_width_m],
        ],
        dtype=np.float32,
    )

    # Belt-texture ROI: slightly inset from edges to avoid edge-rail artifacts in optical flow
    H_w2i, _ = cv2.findHomography(world_points, image_points)
    roi_world = np.array(
        [
            [0.15, 0.08],
            [belt_length_m - 0.15, 0.08],
            [belt_length_m - 0.15, belt_width_m - 0.08],
            [0.15, belt_width_m - 0.08],
        ],
        dtype=np.float32,
    ).reshape(-1, 1, 2)
    belt_texture_roi = cv2.perspectiveTransform(roi_world, H_w2i).reshape(-1, 2).astype(np.int32)

    counting_line_world = np.array(
        [
            [counting_line_m, 0.0],
            [counting_line_m, belt_width_m],
        ],
        dtype=np.float32,
    )

    return BeltCalibration(
        image_points=image_points,
        world_points=world_points,
        belt_polygon=image_points.astype(np.int32),
        belt_texture_roi=belt_texture_roi,
        counting_line_world=counting_line_world,
    )


if __name__ == "__main__":
    calib = build_default_calibration()
    out_path = "conveyor-counter/config/calibration.json"
    calib.save(out_path)
    # Quick round-trip verification
    sample_px = calib.world_to_image(np.array([[2.4, 0.6]], dtype=np.float32))
    sample_m = calib.image_to_world(sample_px)
    print(f"Saved calibration to {out_path}")
    print(f"Round-trip check: (2.4, 0.6) m -> {sample_px[0]} px -> {sample_m[0]} m")
