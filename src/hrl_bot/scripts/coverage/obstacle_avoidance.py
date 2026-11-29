"""Sensor point projection, temporary obstacle replanning, and LiDAR wall repulsion."""

import math
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .grid_planner import (
    CoverageGridMap,
    GridCoveragePlanner,
    Point2D,
    dilate_circle,
    should_reverse_dead_end,
)


SensorPoint = Tuple[float, float, float, float, bool]


def _scan_points_base(
    scan,
    scan_offset: Tuple[float, float, float],
    max_range: Optional[float] = None,
) -> Iterable[Point2D]:
    """Yield (x_base, y_base) points from a LaserScan within [range_min, effective_max]."""
    if scan is None:
        return
    lx_s, ly_s, lyaw_s = scan_offset
    c_s, s_s = math.cos(lyaw_s), math.sin(lyaw_s)
    r_max = scan.range_max if max_range is None else min(scan.range_max, max_range)
    for i, r in enumerate(scan.ranges):
        if not math.isfinite(r) or r < scan.range_min or r > r_max:
            continue
        ang = scan.angle_min + i * scan.angle_increment
        sx, sy = r * math.cos(ang), r * math.sin(ang)
        xb = lx_s + sx * c_s - sy * s_s
        yb = ly_s + sx * s_s + sy * c_s
        yield xb, yb


def collect_sensor_pts(
    pose: Tuple[float, float, float],
    scan,
    scan_offset: Tuple[float, float, float],
    depth_pts: Optional[np.ndarray],
    depth_offset: Tuple[float, float, float],
) -> List[SensorPoint]:
    """Return candidate obstacle points (x_base, y_base, wx, wy, is_depth) from scan and depth."""
    rx, ry, ryaw = pose
    ca_r, sa_r = math.cos(ryaw), math.sin(ryaw)
    pts: List[SensorPoint] = []

    for xb, yb in _scan_points_base(scan, scan_offset, max_range=2.5):
        wx = rx + xb * ca_r - yb * sa_r
        wy = ry + xb * sa_r + yb * ca_r
        pts.append((xb, yb, wx, wy, False))

    if depth_pts is not None:
        lx_d, ly_d, lyaw_d = depth_offset
        c_d, s_d = math.cos(lyaw_d), math.sin(lyaw_d)
        for sx, sy in depth_pts:
            xb = lx_d + float(sx) * c_d - float(sy) * s_d
            yb = ly_d + float(sx) * s_d + float(sy) * c_d
            wx = rx + xb * ca_r - yb * sa_r
            wy = ry + xb * sa_r + yb * ca_r
            pts.append((xb, yb, wx, wy, True))

    return pts


def build_detour_queue(
    grid_map: CoverageGridMap, start_xy: Point2D, pts: Sequence[Point2D]
) -> List[dict]:
    """Convert smoothed detour waypoints into follower queue items with dead-end reverse flags."""
    queue: List[dict] = []
    prev = start_xy
    for i, pt in enumerate(pts):
        is_last = i == len(pts) - 1
        rev = is_last and should_reverse_dead_end(
            grid_map, prev, pt, min_dist=0.05, max_dist=2.0
        )
        queue.append({
            'start': prev,
            'pt': pt,
            'kind': 'DETOUR_RETURN' if is_last else 'DETOUR_PASS',
            'reverse': rev,
        })
        prev = pt
    return queue


def apply_live_end_wall_pullback(
    pose: Tuple[float, float, float],
    seg: dict,
    segments: List[dict],
    seg_idx: int,
    wall_dist_ahead: float,
    robot_front: float,
    end_turn_margin: float,
) -> None:
    """Shift the upcoming SHIFT/LANE join inward when a shifted end wall is detected ahead."""
    sx, sy = seg['start']
    tx, ty = seg['end']
    slen = max(1e-3, math.hypot(tx - sx, ty - sy))
    ux, uy = (tx - sx) / slen, (ty - sy) / slen
    wall_along = (pose[0] - sx) * ux + (pose[1] - sy) * uy + wall_dist_ahead
    turn_m = max(robot_front + 0.15, min(end_turn_margin, 0.62))
    delta_pull = max(0.0, slen - (wall_along - turn_m))
    if delta_pull <= 0.05 or seg_idx + 1 >= len(segments):
        return
    nxt = segments[seg_idx + 1]
    if nxt['kind'] == 'SHIFT' and math.hypot(nxt['start'][0] - tx, nxt['start'][1] - ty) < 0.25:
        nxt['start'] = (nxt['start'][0] - delta_pull * ux, nxt['start'][1] - delta_pull * uy)
        nxt['end'] = (nxt['end'][0] - delta_pull * ux, nxt['end'][1] - delta_pull * uy)
        if seg_idx + 2 < len(segments):
            nxt2 = segments[seg_idx + 2]
            if math.hypot(nxt2['start'][0] - tx, nxt2['start'][1] - nxt['end'][1]) < 0.50:
                nxt2['start'] = nxt['end']


class ReactiveAvoidance:
    """Manages short-lived obstacle stamps, A* bypass replanning, and LiDAR wall repulsion."""

    def __init__(
        self,
        robot_width: float,
        robot_front: float,
        robot_rear: float,
        wall_clearance: float,
        obs_detect_dist: float,
        bypass_margin: float,
        wall_repel_gain: float,
    ):
        self.robot_width = robot_width
        self.robot_front = robot_front
        self.robot_rear = robot_rear
        self.wall_clearance = wall_clearance
        self.obs_detect_dist = obs_detect_dist
        self.bypass_margin = bypass_margin
        self.wall_repel_gain = wall_repel_gain
        self.temp_occ: Optional[np.ndarray] = None
        self.temp_occ_expiry: Optional[np.ndarray] = None

    def reset_grid(self, shape: Tuple[int, int]) -> None:
        """Initialize temporary obstacle masks to match map grid dimensions."""
        mh, mw = shape
        self.temp_occ = np.zeros((mh, mw), dtype=bool)
        self.temp_occ_expiry = np.zeros((mh, mw), dtype=np.float64)

    def detect_ahead(
        self,
        pose: Tuple[float, float, float],
        seg: dict,
        pts: Sequence[SensorPoint],
        grid_map: CoverageGridMap,
        ignore_temp_occ: bool = False,
    ) -> Optional[tuple]:
        """Detect live unmapped/drifted obstacles or shifted end walls blocking the current path."""
        if not pts:
            return None

        rx, ry, _ = pose
        sx, sy = seg['start']
        tx, ty = seg['end']
        seg_len = math.hypot(tx - sx, ty - sy)
        ux, uy = ((tx - sx) / seg_len, (ty - sy) / seg_len) if seg_len > 1e-3 else (1.0, 0.0)
        rem_along = (tx - rx) * ux + (ty - ry) * uy

        half_w = self.robot_width * 0.5
        depth_detect = max(self.obs_detect_dist, 1.35)
        tube_pts = []
        ahead_pts = []
        for xb, yb, wx, wy, is_depth in pts:
            along_seg = (wx - rx) * ux + (wy - ry) * uy
            if 0.05 <= along_seg <= 2.20 and grid_map.wall_dist_at(wx, wy) >= 0.18:
                perp_seg = -(wx - rx) * uy + (wy - ry) * ux
                ahead_pts.append((wx, wy, along_seg, perp_seg))

            max_d = depth_detect if is_depth else self.obs_detect_dist
            lat_tol = half_w + (0.04 if is_depth else 0.01)
            if 0.05 <= xb <= max_d and abs(yb) <= lat_tol:
                if ignore_temp_occ and self.temp_occ is not None:
                    rr, cc = grid_map.world_to_rc(wx, wy)
                    if self.temp_occ[rr, cc]:
                        continue
                if grid_map.wall_dist_at(wx, wy) >= 0.20:
                    tube_pts.append((wx, wy, xb, yb))

        if len(tube_pts) < 3:
            return None

        front_along = min((wx - rx) * ux + (wy - ry) * uy for wx, wy, _, _ in tube_pts)
        # Ignore obstacles located well beyond seg['end'] (mapped walls/shelves we stop short of).
        if seg.get('kind') in ('LANE', 'RETURN') and front_along > max(0.0, rem_along) + 0.25:
            return None

        wall_perps = sorted(
            perp_s for _, _, a_s, perp_s in ahead_pts if abs(a_s - front_along) <= 0.35
        )
        if seg.get('kind') != 'RETURN' and len(wall_perps) >= 10:
            max_gap = max((b - a for a, b in zip(wall_perps, wall_perps[1:])), default=9.9)
            if (wall_perps[-1] - wall_perps[0]) >= 1.10 and max_gap <= 0.30 and rem_along <= 2.5:
                return ('END_WALL', front_along)

        return ('OBSTACLE', [(wx, wy) for wx, wy, _, _ in tube_pts], front_along)

    def replan_around_obstacle(
        self,
        pose: Tuple[float, float, float],
        seg: dict,
        segments: Sequence[dict],
        seg_idx: int,
        obs_world_pts: Sequence[Point2D],
        front_along: float,
        pts: Sequence[SensorPoint],
        grid_map: CoverageGridMap,
        planner: GridCoveragePlanner,
        now: float,
    ) -> Tuple[List[dict], int, str, str]:
        """Stamp temporary live obstacle into occupancy mask and plan smoothed A* bypass."""
        if self.temp_occ is None or self.temp_occ_expiry is None:
            self.reset_grid(grid_map.shape)
        self.temp_occ[now >= self.temp_occ_expiry] = False

        mh, mw = grid_map.shape
        obs_mask = np.zeros((mh, mw), dtype=bool)
        for wx, wy in obs_world_pts:
            r, c = grid_map.world_to_rc(wx, wy)
            obs_mask[r, c] = True

        # Include nearby non-wall points in the ahead band around the blocking cluster.
        rx, ry, _ = pose
        sx, sy = seg['start']
        tx, ty = seg['end']
        seg_len = max(1e-3, math.hypot(tx - sx, ty - sy))
        ux, uy = (tx - sx) / seg_len, (ty - sy) / seg_len
        for _, _, wx, wy, _ in pts:
            along = (wx - rx) * ux + (wy - ry) * uy
            if front_along - 0.10 <= along <= front_along + 0.70 and grid_map.wall_dist_at(wx, wy) >= 0.22:
                r, c = grid_map.world_to_rc(wx, wy)
                obs_mask[r, c] = True

        # Extrude occluded shadow behind sensed front face so A* does not cut early across boxes.
        obs_front_pts = list(np.argwhere(obs_mask))
        ext_steps = int(round(0.65 / grid_map.res))
        for rr, cc in obs_front_pts:
            p0x, p0y = grid_map.rc_to_world(int(rr), int(cc))
            for k in range(1, ext_steps + 1):
                er, ec = grid_map.world_to_rc(
                    p0x + k * grid_map.res * ux, p0y + k * grid_map.res * uy
                )
                if grid_map.raw_occ[er, ec]:
                    break
                obs_mask[er, ec] = True

        dil_rad = max(
            1,
            int(round((self.robot_width * 0.5 + min(0.16, self.bypass_margin * 0.65)) / grid_map.res)),
        )
        inflated = dilate_circle(obs_mask, dil_rad)
        self.temp_occ |= inflated
        self.temp_occ_expiry[inflated] = now + 22.0

        # Keep robot's start neighborhood navigable unless sitting directly on obs_mask.
        sr, sc = grid_map.world_to_rc(rx, ry)
        r_clr = 2
        r0, r1 = max(0, sr - r_clr), min(mh, sr + r_clr + 1)
        c0, c1 = max(0, sc - r_clr), min(mw, sc + r_clr + 1)
        self.temp_occ[r0:r1, c0:c1] &= (~grid_map.nav_mask[r0:r1, c0:c1]) | obs_mask[r0:r1, c0:c1]

        dyn_nav = grid_map.nav_mask & (~self.temp_occ)

        # Candidate resume goals along remaining segment strictly past the extruded shadow.
        proj_now = (rx - sx) * ux + (ry - sy) * uy
        start_a = proj_now + front_along + 0.65 + self.robot_front + 0.40
        cands: List[Point2D] = []
        if start_a < seg_len - 0.10:
            a = start_a
            while a < seg_len - 0.05:
                pt = (sx + a * ux, sy + a * uy)
                rr, cc = grid_map.world_to_rc(pt[0], pt[1])
                if dyn_nav[rr, cc]:
                    cands.append(pt)
                a += 0.35
        if start_a < seg_len - 0.10 or (seg.get('kind') == 'RETURN' and seg_idx == len(segments) - 1):
            rr_end, cc_end = grid_map.world_to_rc(tx, ty)
            if dyn_nav[rr_end, cc_end]:
                cands.append((tx, ty))

        if cands:
            g_idx, bypass_pts, _ = planner.dijkstra_to_any(grid_map, (rx, ry), cands, dyn_nav)
            if g_idx is not None and bypass_pts:
                queue = build_detour_queue(grid_map, (rx, ry), bypass_pts)
                return (
                    queue,
                    seg_idx,
                    'INFO',
                    f'Dynamic obstacle ahead -> A* bypass ({len(bypass_pts)} pts) back onto seg {seg_idx + 1}',
                )

        # If rest of current segment is blocked, jump to next reachable segment.
        nxt_goals: List[Point2D] = []
        nxt_meta: List[Tuple[int, Point2D]] = []
        for si in range(seg_idx + 1, len(segments)):
            ns = segments[si]
            for pt in (ns['start'], ns['end']):
                rr, cc = grid_map.world_to_rc(pt[0], pt[1])
                if dyn_nav[rr, cc]:
                    nxt_goals.append(pt)
                    nxt_meta.append((si, pt))
        if nxt_goals:
            g_idx, bypass_pts, _ = planner.dijkstra_to_any(grid_map, (rx, ry), nxt_goals, dyn_nav)
            if g_idx is not None and bypass_pts:
                si, _ = nxt_meta[g_idx]
                queue = build_detour_queue(grid_map, (rx, ry), bypass_pts)
                return (
                    queue,
                    si,
                    'WARN',
                    f'Segment blocked; skipping ahead via A* to segment {si + 1}/{len(segments)}',
                )

        return (
            [],
            seg_idx + 1,
            'WARN',
            'Dynamic obstacle blocks segment with no bypass; skipping segment',
        )

    def side_wall_repulsion(self, scan, scan_offset: Tuple[float, float, float]) -> float:
        """Compute angular bias from LiDAR side/corner clearance (zero outside deadband)."""
        if scan is None:
            return 0.0

        half_w = self.robot_width * 0.5
        min_lat = max(0.15, half_w - 0.05)
        left_min, right_min = math.inf, math.inf
        for xb, yb in _scan_points_base(scan, scan_offset):
            if not (-self.robot_rear <= xb <= self.robot_front + 0.25):
                continue
            if min_lat <= yb <= 0.70:
                left_min = min(left_min, yb)
            elif -0.70 <= yb <= -min_lat:
                right_min = min(right_min, -yb)

        target_side = half_w + min(0.055, self.wall_clearance * 0.55)
        bias = 0.0
        if left_min < target_side:
            bias -= self.wall_repel_gain * (target_side - left_min)
        if right_min < target_side:
            bias += self.wall_repel_gain * (target_side - right_min)
        return max(-0.45, min(0.45, bias))

    def safe_uturn_sign(
        self, scan, scan_offset: Tuple[float, float, float], fallback_sign: float
    ) -> float:
        """Pick 180-deg turn direction swinging nose toward the wider side in LiDAR."""
        if scan is None:
            return fallback_sign
        left_min, right_min = math.inf, math.inf
        for xb, yb in _scan_points_base(scan, scan_offset):
            if abs(xb) <= 0.25:
                if yb > 0.20:
                    left_min = min(left_min, yb)
                elif yb < -0.20:
                    right_min = min(right_min, -yb)
        if not math.isfinite(left_min) and not math.isfinite(right_min):
            return fallback_sign
        return 1.0 if left_min >= right_min else -1.0
