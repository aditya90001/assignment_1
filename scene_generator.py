import csv
import json
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class SimPackage:
    pkg_id: int
    x_m: float  # center x along belt (0 .. belt_length_m)
    y_m: float  # center y across belt (0 .. belt_width_m)
    w_m: float  # length along belt
    h_m: float  # width across belt
    color_bgr: Tuple[int, int, int]
    crossed_gt: bool = False


class VirtualConveyorCamera:
    """
    Virtual CCTV camera source that mimics cv2.VideoCapture (.read(), .release()).
    Renders a perspective-skewed conveyor belt with non-repeating texture,
    varied packages, and scheduled test scenarios, while logging ground truth
    to a separate CSV file.
    """

    def __init__(
        self,
        width: int = 960,
        height: int = 540,
        fps: float = 25.0,
        belt_length_m: float = 4.0,
        belt_width_m: float = 1.2,
        gt_log_path: str = "outputs/ground_truth.csv",
        seed: int = 42,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.dt = 1.0 / fps
        self.belt_length_m = belt_length_m
        self.belt_width_m = belt_width_m

        self.rng = np.random.default_rng(seed)
        self.frame_idx = 0
        self.timestamp_s = 0.0

        # Top-down belt canvas resolution (250 px per metre)
        self.px_per_m = 250
        self.belt_w_px = int(self.belt_length_m * self.px_per_m)  # 1000
        self.belt_h_px = int(self.belt_width_m * self.px_per_m)   # 300

        # Perspective destination points in the CCTV image (slightly off-angle)
        self.dst_quad = np.array(
            [
                [int(width * 0.08), int(height * 0.34)],   # top-left
                [int(width * 0.94), int(height * 0.28)],   # top-right
                [int(width * 0.96), int(height * 0.78)],   # bottom-right
                [int(width * 0.04), int(height * 0.86)],   # bottom-left
            ],
            dtype=np.float32,
        )
        self.src_quad = np.array(
            [
                [0, 0],
                [self.belt_w_px - 1, 0],
                [self.belt_w_px - 1, self.belt_h_px - 1],
                [0, self.belt_h_px - 1],
            ],
            dtype=np.float32,
        )
        self.warp_matrix = cv2.getPerspectiveTransform(self.src_quad, self.dst_quad)

        # World coordinates (metres) of the 4 belt corners
        self.world_quad_m = np.array(
            [
                [0.0, 0.0],
                [self.belt_length_m, 0.0],
                [self.belt_length_m, self.belt_width_m],
                [0.0, self.belt_width_m],
            ],
            dtype=np.float32,
        )

        # Counting line at x = 2.4 m
        self.counting_line_m = 2.4

        # Non-repeating belt texture (long strip so it doesn't visibly repeat)
        self.texture_len_px = self.belt_w_px * 4
        self.belt_texture = self._create_non_repeating_texture(
            self.texture_len_px, self.belt_h_px
        )
        self.belt_offset_px = 0.0

        # Package state
        self.packages: List[SimPackage] = []
        self.next_pkg_id = 1
        self.gt_count = 0
        self.spawn_schedule_idx = 0
        self.next_spawn_t = 0.2

        # Ground-truth CSV logger
        self.gt_log_path = gt_log_path
        os.makedirs(os.path.dirname(gt_log_path) or ".", exist_ok=True)
        self._gt_file = open(self.gt_log_path, "w", newline="", encoding="utf-8")
        self._gt_writer = csv.writer(self._gt_file)
        self._gt_writer.writerow(
            ["frame_idx", "timestamp_s", "scenario", "belt_speed_mps", "gt_count", "packages_json"]
        )

        # Distinct package colours (BGR)
        self._palette = [
            (40, 140, 230),   # orange-brown
            (60, 180, 75),    # green
            (210, 130, 40),   # blue
            (50, 60, 220),    # red
            (180, 90, 190),   # purple
            (45, 200, 220),   # yellow
        ]

    def _create_non_repeating_texture(self, width_px: int, height_px: int) -> np.ndarray:
        """Create a dark belt surface with rich, non-repeating visual features for optical flow."""
        base = np.full((height_px, width_px, 3), (48, 50, 54), dtype=np.uint8)

        # Multi-scale random speckles
        noise_fine = self.rng.integers(-14, 15, size=(height_px, width_px, 1), dtype=np.int16)
        base = np.clip(base.astype(np.int16) + noise_fine, 0, 255).astype(np.uint8)

        # Random non-repeating beltwear marks, rivets, and subtle scuff lines
        for _ in range(900):
            x = int(self.rng.integers(0, width_px))
            y = int(self.rng.integers(8, height_px - 8))
            r = int(self.rng.integers(2, 6))
            shade = int(self.rng.integers(70, 115))
            cv2.circle(base, (x, y), r, (shade, shade + 2, shade + 4), -1)

        for _ in range(250):
            x1 = int(self.rng.integers(0, width_px - 40))
            y1 = int(self.rng.integers(10, height_px - 10))
            x2 = x1 + int(self.rng.integers(12, 45))
            y2 = y1 + int(self.rng.integers(-8, 9))
            shade = int(self.rng.integers(65, 105))
            cv2.line(base, (x1, y1), (x2, y2), (shade, shade, shade + 3), 1)

        # Belt edge rails
        cv2.rectangle(base, (0, 0), (width_px - 1, 6), (85, 88, 92), -1)
        cv2.rectangle(base, (0, height_px - 7), (width_px - 1, height_px - 1), (85, 88, 92), -1)
        return base

    def _get_scenario_and_speed(self, t: float) -> Tuple[str, float, float]:
        """
        Return (scenario_name, belt_speed_mps, brightness_scale) for timestamp t.
        Cycles every 40 seconds so all test cases appear in a short demo.
        """
        cycle_t = t % 40.0
        if cycle_t < 10.0:
            return "normal_flow", 0.60, 1.0
        elif cycle_t < 18.0:
            return "touching_and_uneven", 0.60, 1.0
        elif cycle_t < 21.0:
            # Gradual slowdown 0.60 -> 0.0
            alpha = (cycle_t - 18.0) / 3.0
            return "slowdown", max(0.0, 0.60 * (1.0 - alpha)), 1.0
        elif cycle_t < 24.0:
            return "stopped", 0.0, 1.0
        elif cycle_t < 27.0:
            # Restart 0.0 -> 0.60
            alpha = (cycle_t - 24.0) / 3.0
            return "restart", min(0.60, 0.60 * alpha), 1.0
        elif cycle_t < 34.0:
            # Lighting variation (dimmer then brighter)
            bright = 0.65 if cycle_t < 30.5 else 1.30
            return "lighting_change", 0.60, bright
        else:
            return "partial_occlusion", 0.60, 1.0

    def _spawn_if_needed(self, t: float, scenario: str, belt_speed: float) -> None:
        if belt_speed < 0.05 or t < self.next_spawn_t:
            return

        color = self._palette[self.next_pkg_id % len(self._palette)]
        w_m = float(self.rng.uniform(0.28, 0.40))
        h_m = float(self.rng.uniform(0.24, 0.36))
        y_m = float(self.rng.uniform(0.28, self.belt_width_m - 0.28))

        if scenario == "touching_and_uneven" and (self.next_pkg_id % 3 == 0):
            # Spawn a touching pair (gap = 0)
            pkg1 = SimPackage(
                pkg_id=self.next_pkg_id,
                x_m=-w_m * 0.5,
                y_m=y_m,
                w_m=w_m,
                h_m=h_m,
                color_bgr=color,
            )
            self.next_pkg_id += 1
            color2 = self._palette[self.next_pkg_id % len(self._palette)]
            w2 = float(self.rng.uniform(0.26, 0.36))
            pkg2 = SimPackage(
                pkg_id=self.next_pkg_id,
                x_m=pkg1.x_m - (w_m * 0.5 + w2 * 0.5),
                y_m=np.clip(y_m + float(self.rng.uniform(-0.04, 0.04)), 0.25, self.belt_width_m - 0.25),
                w_m=w2,
                h_m=h_m,
                color_bgr=color2,
            )
            self.next_pkg_id += 1
            self.packages.extend([pkg1, pkg2])
            self.next_spawn_t = t + float(self.rng.uniform(1.8, 2.8))
        else:
            pkg = SimPackage(
                pkg_id=self.next_pkg_id,
                x_m=-w_m * 0.5,
                y_m=y_m,
                w_m=w_m,
                h_m=h_m,
                color_bgr=color,
            )
            self.next_pkg_id += 1
            self.packages.append(pkg)
            gap_s = 1.6 if scenario != "touching_and_uneven" else float(self.rng.uniform(1.0, 2.6))
            self.next_spawn_t = t + gap_s

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Generate and return the next synthetic CCTV frame."""
        scenario, belt_speed, brightness = self._get_scenario_and_speed(self.timestamp_s)

        # Advance belt texture offset
        self.belt_offset_px = (self.belt_offset_px + belt_speed * self.dt * self.px_per_m) % (
            self.texture_len_px - self.belt_w_px
        )
        start_x = int(self.belt_offset_px)
        belt_canvas = self.belt_texture[:, start_x : start_x + self.belt_w_px].copy()

        # Spawn & update packages
        self._spawn_if_needed(self.timestamp_s, scenario, belt_speed)
        dx_m = belt_speed * self.dt
        active_packages: List[SimPackage] = []
        for pkg in self.packages:
            prev_x = pkg.x_m
            pkg.x_m += dx_m
            if not pkg.crossed_gt and prev_x < self.counting_line_m <= pkg.x_m:
                pkg.crossed_gt = True
                self.gt_count += 1
            if pkg.x_m - pkg.w_m * 0.5 <= self.belt_length_m + 0.2:
                active_packages.append(pkg)
        self.packages = active_packages

        # Draw packages on top-down belt canvas
        for pkg in self.packages:
            cx = int(pkg.x_m * self.px_per_m)
            cy = int(pkg.y_m * self.px_per_m)
            half_w = int(pkg.w_m * self.px_per_m * 0.5)
            half_h = int(pkg.h_m * self.px_per_m * 0.5)
            x1, y1 = cx - half_w, cy - half_h
            x2, y2 = cx + half_w, cy + half_h
            cv2.rectangle(belt_canvas, (x1, y1), (x2, y2), pkg.color_bgr, -1)
            cv2.rectangle(belt_canvas, (x1, y1), (x2, y2), (25, 25, 25), 2)

        # Warp belt canvas into CCTV perspective
        frame = np.full((self.height, self.width, 3), (28, 30, 34), dtype=np.uint8)
        warped_belt = cv2.warpPerspective(belt_canvas, self.warp_matrix, (self.width, self.height))
        mask = np.zeros((self.height, self.width), dtype=np.uint8)
        cv2.fillConvexPoly(mask, self.dst_quad.astype(np.int32), 255)
        frame[mask > 0] = warped_belt[mask > 0]

        # Partial occlusion scenario: overhead beam across a narrow strip
        if scenario == "partial_occlusion":
            beam_x1 = int(self.width * 0.44)
            beam_x2 = int(self.width * 0.49)
            cv2.rectangle(frame, (beam_x1, 0), (beam_x2, self.height), (22, 24, 28), -1)

        # Apply lighting variation
        if brightness != 1.0:
            frame = np.clip(frame.astype(np.float32) * brightness, 0, 255).astype(np.uint8)

        # Log ground truth separately (never returned to CV pipeline)
        gt_pkgs = [
            {"id": p.pkg_id, "x_m": round(p.x_m, 4), "y_m": round(p.y_m, 4)}
            for p in self.packages
        ]
        self._gt_writer.writerow(
            [
                self.frame_idx,
                round(self.timestamp_s, 4),
                scenario,
                round(belt_speed, 4),
                self.gt_count,
                json.dumps(gt_pkgs),
            ]
        )

        self.frame_idx += 1
        self.timestamp_s += self.dt
        return True, frame

    def release(self) -> None:
        if hasattr(self, "_gt_file") and not self._gt_file.closed:
            self._gt_file.close()
