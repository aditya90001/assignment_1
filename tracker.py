from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Tuple

import numpy as np

from detector import Detection


@dataclass
class Track:
    track_id: int
    bbox: Tuple[int, int, int, int]
    center: Tuple[int, int]
    last_seen_t: float
    missed_frames: int = 0
    counted: bool = False
    # Stores recent (timestamp_s, (cx, cy)) observations
    history: Deque[Tuple[float, Tuple[int, int]]] = field(
        default_factory=lambda: deque(maxlen=30)
    )


def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / float(union) if union > 0 else 0.0


class PackageTracker:
    """
    Associates package detections across frames using centroid distance and IoU,
    maintains persistent IDs across brief occlusions, and expires stale tracks.
    """

    def __init__(
        self,
        max_distance_px: float = 75.0,
        min_iou: float = 0.05,
        max_missed_frames: int = 12,
        history_len: int = 30,
    ) -> None:
        self.max_distance_px = max_distance_px
        self.min_iou = min_iou
        self.max_missed_frames = max_missed_frames
        self.history_len = history_len
        self.next_id = 1
        self.tracks: Dict[int, Track] = {}

    def update(self, detections: List[Detection], timestamp_s: float) -> List[Track]:
        """Update active tracks with current frame detections and return active tracks."""
        if not self.tracks:
            for det in detections:
                self._create_track(det, timestamp_s)
            return list(self.tracks.values())

        track_ids = list(self.tracks.keys())
        matched_tracks = set()
        matched_dets = set()

        if detections:
            # Build cost matrix combining normalized centroid distance and (1 - IoU)
            pairs: List[Tuple[float, int, int]] = []
            for t_idx, tid in enumerate(track_ids):
                trk = self.tracks[tid]
                tx, ty = trk.center
                for d_idx, det in enumerate(detections):
                    dx, dy = det.center
                    dist = float(np.hypot(dx - tx, dy - ty))
                    iou = _compute_iou(trk.bbox, det.bbox)
                    if dist <= self.max_distance_px or iou >= self.min_iou:
                        cost = (dist / self.max_distance_px) + (1.0 - iou)
                        pairs.append((cost, t_idx, d_idx))

            pairs.sort(key=lambda item: item[0])
            for _, t_idx, d_idx in pairs:
                if t_idx in matched_tracks or d_idx in matched_dets:
                    continue
                tid = track_ids[t_idx]
                det = detections[d_idx]
                trk = self.tracks[tid]
                trk.bbox = det.bbox
                trk.center = det.center
                trk.last_seen_t = timestamp_s
                trk.missed_frames = 0
                trk.history.append((timestamp_s, det.center))
                matched_tracks.add(t_idx)
                matched_dets.add(d_idx)

        # Increment missed_frames for unmatched tracks and expire stale ones
        for t_idx, tid in enumerate(track_ids):
            if t_idx not in matched_tracks:
                self.tracks[tid].missed_frames += 1
                if self.tracks[tid].missed_frames > self.max_missed_frames:
                    del self.tracks[tid]

        # Create new tracks for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_dets:
                self._create_track(det, timestamp_s)

        return list(self.tracks.values())

    def _create_track(self, det: Detection, timestamp_s: float) -> None:
        trk = Track(
            track_id=self.next_id,
            bbox=det.bbox,
            center=det.center,
            last_seen_t=timestamp_s,
            missed_frames=0,
            counted=False,
            history=deque([(timestamp_s, det.center)], maxlen=self.history_len),
        )
        self.tracks[self.next_id] = trk
        self.next_id += 1
