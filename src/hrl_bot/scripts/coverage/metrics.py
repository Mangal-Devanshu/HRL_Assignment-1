"""Robot footprint coverage tracking, revisit overlap counting, and grid encoding."""

import math
from typing import Optional, Tuple

import numpy as np


class FootprintTracker:
    """Tracks swept floor coverage and revisit overlap over the cleanable grid mask."""

    def __init__(
        self,
        grid_origin: Tuple[float, float],
        grid_res: float,
        grid_shape: Tuple[int, int],
        cleanable_mask: np.ndarray,
        robot_width: float,
        robot_front: float,
        robot_rear: float,
        revisit_travel_m: float,
    ):
        self.grid_origin = grid_origin
        self.grid_res = grid_res
        self.grid_shape = grid_shape
        self.cleanable_mask = cleanable_mask
        self.robot_width = robot_width
        self.robot_front = robot_front
        self.robot_rear = robot_rear
        self.revisit_travel_m = revisit_travel_m

        mh, mw = grid_shape
        self.visit_count = np.zeros((mh, mw), dtype=np.int32)
        self.last_visit_travel = np.full((mh, mw), -1.0, dtype=np.float32)
        self.prev_pose_xy: Optional[Tuple[float, float]] = None
        self.cumulative_travel = 0.0

    def update(self, pose: Tuple[float, float, float]) -> None:
        """Stamp the oriented rectangular robot footprint onto cleanable cells."""
        rx, ry, ryaw = pose
        if self.prev_pose_xy is not None:
            self.cumulative_travel += math.hypot(
                rx - self.prev_pose_xy[0], ry - self.prev_pose_xy[1]
            )
        self.prev_pose_xy = (rx, ry)

        mh, mw = self.grid_shape
        ox, oy = self.grid_origin
        res = self.grid_res
        pad = max(self.robot_front, self.robot_rear, self.robot_width * 0.5) + res

        c0 = max(0, int((rx - pad - ox) / res))
        c1 = min(mw, int((rx + pad - ox) / res) + 1)
        r0 = max(0, int((ry - pad - oy) / res))
        r1 = min(mh, int((ry + pad - oy) / res) + 1)
        if c0 >= c1 or r0 >= r1:
            return

        xs = ox + (np.arange(c0, c1) + 0.5) * res
        ys = oy + (np.arange(r0, r1) + 0.5) * res
        xx, yy = np.meshgrid(xs, ys)
        dx, dy = xx - rx, yy - ry
        ca, sa = math.cos(ryaw), math.sin(ryaw)
        lx = dx * ca + dy * sa
        ly = -dx * sa + dy * ca

        half_w = self.robot_width * 0.5
        in_fp = (
            (lx >= -self.robot_rear)
            & (lx <= self.robot_front)
            & (ly >= -half_w)
            & (ly <= half_w)
            & self.cleanable_mask[r0:r1, c0:c1]
        )
        if not np.any(in_fp):
            return

        vc = self.visit_count[r0:r1, c0:c1]
        lt = self.last_visit_travel[r0:r1, c0:c1]

        first_visit = in_fp & (vc == 0)
        revisit = in_fp & (vc >= 1) & ((self.cumulative_travel - lt) >= self.revisit_travel_m)
        same_pass = in_fp & (vc >= 1) & (~revisit)

        vc[first_visit] = 1
        vc[revisit] += 1
        lt[first_visit | revisit | same_pass] = self.cumulative_travel

    def compute_metrics(self) -> Tuple[float, float, int, int, int]:
        """Return (coverage_pct, overlap_pct, covered_cells, overlapped_cells, cleanable_cells)."""
        cleanable = int(self.cleanable_mask.sum())
        if cleanable == 0:
            return 0.0, 0.0, 0, 0, 0
        covered = int((self.visit_count >= 1).sum())
        overlapped = int((self.visit_count >= 2).sum())
        cov_pct = 100.0 * covered / cleanable
        ovl_pct = (100.0 * overlapped / covered) if covered > 0 else 0.0
        return cov_pct, ovl_pct, covered, overlapped, cleanable

    def build_grid_data(self) -> np.ndarray:
        """Encode coverage grid states (-1 non-cleanable, 0 unvisited, 50 once, 90 >=2x)."""
        mh, mw = self.grid_shape
        data = np.full((mh, mw), -1, dtype=np.int8)
        data[self.cleanable_mask] = 0
        data[self.visit_count == 1] = 50
        data[self.visit_count >= 2] = 90
        return data
