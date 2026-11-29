"""Pure grid mapping, Boustrophedon Cellular Decomposition, and Dijkstra transit planner."""

from collections import deque
from dataclasses import dataclass
import heapq
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


Point2D = Tuple[float, float]


def wrap_angle(a: float) -> float:
    """Wrap an angle in radians into [-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q) -> float:
    """Extract planar yaw angle in radians from a quaternion-like object."""
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def dilate_circle(mask: np.ndarray, rad_px: int) -> np.ndarray:
    """Morphologically dilate a boolean 2D mask by a discrete disk of radius rad_px."""
    if rad_px <= 0:
        return mask.copy()
    h, w = mask.shape
    out = mask.copy()
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return out
    for dy in range(-rad_px, rad_px + 1):
        for dx in range(-rad_px, rad_px + 1):
            if dy * dy + dx * dx <= rad_px * rad_px:
                out[np.clip(ys + dy, 0, h - 1), np.clip(xs + dx, 0, w - 1)] = True
    return out


def bfs_reach(walkable: np.ndarray, sr: int, sc: int) -> np.ndarray:
    """Return 4-connected boolean region reachable from (sr, sc) within walkable."""
    h, w = walkable.shape
    vis = np.zeros((h, w), dtype=bool)
    if not (0 <= sr < h and 0 <= sc < w) or not walkable[sr, sc]:
        return vis
    q = deque([(sr, sc)])
    vis[sr, sc] = True
    while q:
        r, c = q.popleft()
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and walkable[nr, nc] and not vis[nr, nc]:
                vis[nr, nc] = True
                q.append((nr, nc))
    return vis


def chamfer_dist_m(blocked: np.ndarray, res: float) -> np.ndarray:
    """Fast vectorized two-pass Chamfer distance transform in meters."""
    h, w = blocked.shape
    d = np.where(blocked, 0.0, 1e6).astype(np.float32)
    s2 = np.float32(1.4142135)
    for r in range(1, h):
        up = d[r - 1]
        cand = np.minimum(up + 1.0, np.roll(up, 1) + s2)
        cand = np.minimum(cand, np.roll(up, -1) + s2)
        d[r] = np.minimum(d[r], cand)
    for r in range(h - 2, -1, -1):
        dn = d[r + 1]
        cand = np.minimum(dn + 1.0, np.roll(dn, 1) + s2)
        cand = np.minimum(cand, np.roll(dn, -1) + s2)
        d[r] = np.minimum(d[r], cand)
    for c in range(1, w):
        lf = d[:, c - 1]
        cand = np.minimum(lf + 1.0, np.roll(lf, 1) + s2)
        cand = np.minimum(cand, np.roll(lf, -1) + s2)
        d[:, c] = np.minimum(d[:, c], cand)
    for c in range(w - 2, -1, -1):
        rt = d[:, c + 1]
        cand = np.minimum(rt + 1.0, np.roll(rt, 1) + s2)
        cand = np.minimum(cand, np.roll(rt, -1) + s2)
        d[:, c] = np.minimum(d[:, c], cand)
    return d * res


def runs_1d(arr: np.ndarray) -> List[Tuple[int, int]]:
    """Return inclusive (start, end) index runs of True entries in a 1D boolean array."""
    runs: List[Tuple[int, int]] = []
    in_r = False
    s = 0
    for i, v in enumerate(arr):
        if v and not in_r:
            in_r = True
            s = i
        elif not v and in_r:
            in_r = False
            runs.append((s, i - 1))
    if in_r:
        runs.append((s, len(arr) - 1))
    return runs


def nearest_true(r: int, c: int, mask: np.ndarray) -> Tuple[int, int]:
    """Return nearest (row, col) where mask is True relative to (r, c)."""
    if mask[r, c]:
        return r, c
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return r, c
    d2 = (ys - r) ** 2 + (xs - c) ** 2
    idx = int(np.argmin(d2))
    return int(ys[idx]), int(xs[idx])


def los_clear(p0: Tuple[int, int], p1: Tuple[int, int], nav_mask: np.ndarray) -> bool:
    """Check discrete line-of-sight clearance across nav_mask between two grid cells."""
    r0, c0 = p0
    r1, c1 = p1
    n = max(abs(r1 - r0), abs(c1 - c0))
    if n <= 1:
        return True
    for i in range(1, n):
        r = int(round(r0 + (r1 - r0) * i / n))
        c = int(round(c0 + (c1 - c0) * i / n))
        if not nav_mask[r, c]:
            return False
    return True


def bcd_split(safe_mask: np.ndarray, jump_px: int) -> List[dict]:
    """Split safe free space into monotone boustrophedon cells along X columns."""
    _, w = safe_mask.shape
    active, done, next_id = [], [], 0
    for c in range(w):
        runs = runs_1d(safe_mask[:, c])
        ov_prev = {i: [] for i in range(len(active))}
        ov_curr = {j: [] for j in range(len(runs))}
        for i, cell in enumerate(active):
            pr0, pr1 = cell['last']
            for j, (cr0, cr1) in enumerate(runs):
                if not (cr1 < pr0 or cr0 > pr1):
                    ov_prev[i].append(j)
                    ov_curr[j].append(i)

        new_active, used_runs = [], set()
        for i, cell in enumerate(active):
            js = ov_prev[i]
            if len(js) == 1 and len(ov_curr[js[0]]) == 1:
                j = js[0]
                pr0, pr1 = cell['last']
                cr0, cr1 = runs[j]
                if abs(cr0 - pr0) <= jump_px and abs(cr1 - pr1) <= jump_px:
                    used_runs.add(j)
                    cell['cols'][c] = (cr0, cr1)
                    cell['last'] = (cr0, cr1)
                    new_active.append(cell)
                    continue
            done.append(cell)

        for j, run in enumerate(runs):
            if j not in used_runs:
                next_id += 1
                new_active.append({'id': next_id, 'cols': {c: run}, 'last': run})
        active = new_active

    done.extend(active)
    return done


@dataclass
class CoverageGridMap:
    """Precomputed occupancy, reachability, and Chamfer distance grids for one static map."""

    origin: Tuple[float, float]
    res: float
    shape: Tuple[int, int]
    robot_width: float
    raw_occ: np.ndarray
    cleanable_mask: np.ndarray
    clean_blocked: np.ndarray
    wall_dist_m: np.ndarray
    nav_mask: np.ndarray
    cost_map: np.ndarray

    def world_to_rc(self, x: float, y: float) -> Tuple[int, int]:
        """Convert world (x, y) meters into clamped grid (row, col) indices."""
        mh, mw = self.shape
        ox, oy = self.origin
        c = int(round((x - ox) / self.res - 0.5))
        r = int(round((y - oy) / self.res - 0.5))
        return max(0, min(mh - 1, r)), max(0, min(mw - 1, c))

    def rc_to_world(self, r: int, c: int) -> Point2D:
        """Convert grid (row, col) cell center into world (x, y) meters."""
        ox, oy = self.origin
        return ox + (c + 0.5) * self.res, oy + (r + 0.5) * self.res

    def wall_dist_at(self, x: float, y: float) -> float:
        """Return distance transform value in meters at world (x, y)."""
        r, c = self.world_to_rc(x, y)
        return float(self.wall_dist_m[r, c])

    def wall_ahead_clear_m(
        self,
        x: float,
        y: float,
        dx: float,
        dy: float,
        max_scan: float,
        check_band: bool = True,
    ) -> float:
        """Ray-cast across the cleanable mask along (dx, dy) and return obstacle clearance distance."""
        mh, mw = self.shape
        ox, oy = self.origin
        res = self.res
        px, py = -dy, dx
        if check_band:
            band_edge = self.robot_width * 0.5 + 0.04
            lat_offs: Tuple[float, ...] = (0.0, -0.18, 0.18, -band_edge, band_edge)
        else:
            lat_offs = (0.0, -0.10, 0.10)
        steps = max(1, int(max_scan / (res * 0.5)))
        for k in range(1, steps + 1):
            d = k * res * 0.5
            bx = x + dx * d
            by = y + dy * d
            for loff in lat_offs:
                c = int((bx + px * loff - ox) / res)
                r = int((by + py * loff - oy) / res)
                if not (0 <= r < mh and 0 <= c < mw) or self.clean_blocked[r, c]:
                    return d
        return max_scan + 0.5


def should_reverse_dead_end(
    grid_map: CoverageGridMap,
    start_pt: Point2D,
    end_pt: Point2D,
    min_dist: float = 0.04,
    max_dist: float = 2.5,
) -> bool:
    """Return True when backing out to end_pt avoids turning toward a tight dead-end wall."""
    dist = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
    if not (min_dist < dist < max_dist):
        return False
    ux = (end_pt[0] - start_pt[0]) / max(1e-3, dist)
    uy = (end_pt[1] - start_pt[1]) / max(1e-3, dist)
    d_ahead = grid_map.wall_ahead_clear_m(end_pt[0], end_pt[1], ux, uy, 0.62, check_band=False)
    d_behind = grid_map.wall_ahead_clear_m(end_pt[0], end_pt[1], -ux, -uy, 0.80, check_band=False)
    return d_ahead < 0.58 and d_behind > d_ahead + 0.05


class GridCoveragePlanner:
    """Builds coverage cells via BCD, plans serpentine strokes, and chains cells via Dijkstra."""

    def __init__(
        self,
        robot_width: float,
        robot_front: float,
        overlap: float,
        wall_clearance: float,
        end_turn_margin: float,
    ):
        self.robot_width = robot_width
        self.robot_front = robot_front
        self.overlap = overlap
        self.wall_clearance = wall_clearance
        self.end_turn_margin = end_turn_margin

    def dijkstra_to_any(
        self,
        grid_map: CoverageGridMap,
        start_xy: Point2D,
        goals_xy: Sequence[Point2D],
        nav_mask: np.ndarray,
    ) -> Tuple[Optional[int], Optional[List[Point2D]], float]:
        """Run weighted Dijkstra from start_xy to nearest goal; return (goal_idx, smoothed_pts, cost_m)."""
        mh, mw = nav_mask.shape
        sr, sc = nearest_true(*grid_map.world_to_rc(start_xy[0], start_xy[1]), nav_mask)
        goal_rc_map: Dict[Tuple[int, int], List[Tuple[int, Point2D]]] = {}
        for g_idx, gxy in enumerate(goals_xy):
            gr, gc = nearest_true(*grid_map.world_to_rc(gxy[0], gxy[1]), nav_mask)
            goal_rc_map.setdefault((gr, gc), []).append((g_idx, gxy))

        if (sr, sc) in goal_rc_map:
            g_idx, gxy = goal_rc_map[(sr, sc)][0]
            pts = [gxy] if math.hypot(gxy[0] - start_xy[0], gxy[1] - start_xy[1]) > 0.04 else []
            return g_idx, pts, 0.0

        pq = [(0.0, sr, sc)]
        g_score = {(sr, sc): 0.0}
        parent: Dict[Tuple[int, int], Tuple[int, int]] = {}
        nbrs = (
            (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
            (1, 1, 1.414), (1, -1, 1.414), (-1, 1, 1.414), (-1, -1, 1.414),
        )
        hit = None
        while pq:
            g, r, c = heapq.heappop(pq)
            if g > g_score.get((r, c), 1e18):
                continue
            if (r, c) in goal_rc_map:
                hit = (r, c)
                break
            for dr, dc, step in nbrs:
                nr, nc = r + dr, c + dc
                if not (0 <= nr < mh and 0 <= nc < mw) or not nav_mask[nr, nc]:
                    continue
                ng = g + step * float(grid_map.cost_map[nr, nc])
                if ng < g_score.get((nr, nc), 1e18):
                    g_score[(nr, nc)] = ng
                    parent[(nr, nc)] = (r, c)
                    heapq.heappush(pq, (ng, nr, nc))

        if hit is None:
            return None, None, 1e18

        g_idx, gxy = goal_rc_map[hit][0]
        path_rc = [hit]
        cur = hit
        while cur != (sr, sc):
            cur = parent[cur]
            path_rc.append(cur)
        path_rc.reverse()

        smoothed = [path_rc[0]]
        idx = 0
        while idx < len(path_rc) - 1:
            furthest = idx + 1
            for k in range(len(path_rc) - 1, idx + 1, -1):
                if los_clear(path_rc[idx], path_rc[k], nav_mask):
                    furthest = k
                    break
            smoothed.append(path_rc[furthest])
            idx = furthest

        pts = [grid_map.rc_to_world(r, c) for r, c in smoothed[1:]]
        if pts:
            pts[-1] = gxy
        else:
            pts = [gxy]
        return g_idx, pts, g_score[hit] * grid_map.res

    def build_cell_strokes(
        self, grid_map: CoverageGridMap, cell: dict
    ) -> List[Tuple[Point2D, Point2D, str]]:
        """Plan boustrophedon lane and shift strokes inside one decomposed BCD cell."""
        mh, mw = grid_map.shape
        ox, oy = grid_map.origin
        res = grid_map.res
        cs = sorted(cell['cols'])
        rmin = min(v[0] for v in cell['cols'].values())
        rmax = max(v[1] for v in cell['cols'].values())
        wm = len(cs) * res
        hm = (rmax - rmin + 1) * res
        vertical = hm > wm * 1.35 and wm < 1.35

        mask = np.zeros((mh, mw), dtype=bool)
        for col_i, (ra, rb) in cell['cols'].items():
            mask[ra : rb + 1, col_i] = True

        if not vertical:
            p0_all, p1_all = rmin, rmax
            p_world = lambda idx: oy + (idx + 0.5) * res
            a_world = lambda idx: ox + (idx + 0.5) * res
            to_xy = lambda a_w, p_w: (a_w, p_w)
            axis_dir = (1.0, 0.0)
            p_lo_samples = [v[0] for v in cell['cols'].values()]
            p_hi_samples = [v[1] for v in cell['cols'].values()]
        else:
            p0_all, p1_all = cs[0], cs[-1]
            p_world = lambda idx: ox + (idx + 0.5) * res
            a_world = lambda idx: oy + (idx + 0.5) * res
            to_xy = lambda a_w, p_w: (p_w, a_w)
            axis_dir = (0.0, 1.0)
            row_runs = [runs_1d(mask[r, :]) for r in range(rmin, rmax + 1)]
            p_lo_samples = [rr[0][0] for rr in row_runs if rr]
            p_hi_samples = [rr[-1][1] for rr in row_runs if rr]

        p_min_w = p_world(p0_all)
        p_max_w = p_world(p1_all)
        span_w = p_max_w - p_min_w
        med_span = (
            float(np.median([(b - a + 1) * res for a, b in zip(p_lo_samples, p_hi_samples)]))
            if p_lo_samples
            else span_w
        )
        narrow_channel = span_w < 0.72 or med_span < 0.85
        if narrow_channel and len(p_lo_samples) >= 8:
            p_min_w = p_world(int(np.percentile(p_lo_samples, 20)))
            p_max_w = p_world(int(np.percentile(p_hi_samples, 80)))
            span_w = max(0.0, p_max_w - p_min_w)
        elif len(p_lo_samples) >= 12:
            p_min_w = p_world(int(np.percentile(p_lo_samples, 5)))
            p_max_w = p_world(int(np.percentile(p_hi_samples, 95)))
            span_w = max(0.0, p_max_w - p_min_w)

        extra_pad = max(0.0, self.wall_clearance - 0.05)
        if narrow_channel:
            inset = min(0.16, max(0.0, 0.5 * (span_w - 0.28)))
            p_min_eff = p_min_w + inset
            p_max_eff = p_max_w - inset
        elif span_w > 2.0 * extra_pad + 0.16:
            p_min_eff = p_min_w + extra_pad
            p_max_eff = p_max_w - extra_pad
        else:
            p_min_eff, p_max_eff = p_min_w, p_max_w

        lane_shift = max(0.10, self.robot_width * (1.0 - self.overlap))
        eff_span = max(0.0, p_max_eff - p_min_eff)
        if eff_span < 0.20:
            lane_ps = [0.5 * (p_min_eff + p_max_eff)]
        elif narrow_channel:
            lane_ps = [p_min_eff, p_max_eff]
        else:
            n_lanes = max(2, int(math.ceil(eff_span / lane_shift)) + 1)
            lane_ps = np.linspace(p_min_eff, p_max_eff, n_lanes).tolist()

        turn_margin = max(self.robot_front + 0.15, min(self.end_turn_margin, 0.62))
        raw_lanes = []
        for li, pw in enumerate(lane_ps):
            p_idx = int(round((pw - (oy if not vertical else ox)) / res - 0.5))
            p_idx = max(p0_all, min(p1_all, p_idx))
            if not vertical:
                sl = mask[max(p0_all, p_idx - 1) : min(p1_all + 1, p_idx + 2), :]
                runs = runs_1d(np.any(sl, axis=0))
            else:
                sl = mask[:, max(p0_all, p_idx - 1) : min(p1_all + 1, p_idx + 2)]
                runs = runs_1d(np.any(sl, axis=1))
            if not runs:
                continue

            merged = [runs[0]]
            for a0, a1 in runs[1:]:
                if a0 - merged[-1][1] <= 3:
                    merged[-1] = (merged[-1][0], a1)
                else:
                    merged.append((a0, a1))

            for a0, a1 in merged:
                aw0, aw1 = a_world(a0), a_world(a1)
                if aw1 - aw0 < 0.20 and len(lane_ps) > 1:
                    continue
                x0, y0 = to_xy(aw0, pw)
                x1, y1 = to_xy(aw1, pw)
                d_neg = grid_map.wall_ahead_clear_m(x0, y0, -axis_dir[0], -axis_dir[1], turn_margin)
                if d_neg < turn_margin:
                    aw0 += (turn_margin - d_neg)
                d_pos = grid_map.wall_ahead_clear_m(x1, y1, axis_dir[0], axis_dir[1], turn_margin)
                if d_pos < turn_margin:
                    aw1 -= (turn_margin - d_pos)
                if aw1 - aw0 < 0.30:
                    continue
                p_start = to_xy(aw0, pw)
                p_end = to_xy(aw1, pw)
                if li % 2 == 1:
                    p_start, p_end = p_end, p_start
                raw_lanes.append((p_start, p_end, pw, aw0, aw1, to_xy))

        if not raw_lanes:
            return []

        p_mid = 0.5 * (p_min_w + p_max_w)
        strokes: List[Tuple[Point2D, Point2D, str]] = []
        for idx, (s_pt, e_pt, pw, aw0, aw1, to_xy_fn) in enumerate(raw_lanes):
            if idx > 0:
                prev_e = raw_lanes[idx - 1][1]
                gap = math.hypot(s_pt[0] - prev_e[0], s_pt[1] - prev_e[1])
                if narrow_channel and gap < 0.70 and (aw1 - aw0) > 1.0:
                    a_prev = prev_e[1] if vertical else prev_e[0]
                    mid_pt = to_xy_fn(a_prev, p_mid)
                    taper_dir = -1.0 if a_prev >= 0.5 * (aw0 + aw1) else 1.0
                    entry_pt = to_xy_fn(a_prev + taper_dir * min(0.90, 0.35 * (aw1 - aw0)), pw)
                    strokes.append((prev_e, mid_pt, 'SHIFT'))
                    strokes.append((mid_pt, entry_pt, 'SHIFT'))
                    strokes.append((entry_pt, e_pt, 'LANE'))
                    continue
                if gap > 0.04:
                    strokes.append((prev_e, s_pt, 'SHIFT'))
            strokes.append((s_pt, e_pt, 'LANE'))
        return strokes

    def inward_standoff(self, grid_map: CoverageGridMap, pt: Point2D) -> Point2D:
        """If pt is <0.56m from a wall, find nearest safe cell >=0.58m inward for nose-safe turns."""
        if grid_map.wall_dist_at(pt[0], pt[1]) >= 0.56:
            return pt
        sr, sc = grid_map.world_to_rc(pt[0], pt[1])
        mh, mw = grid_map.shape
        best = None
        max_r = int(round(0.95 / grid_map.res))
        for dr in range(-max_r, max_r + 1):
            for dc in range(-max_r, max_r + 1):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < mh and 0 <= nc < mw and grid_map.nav_mask[nr, nc]:
                    nwd = float(grid_map.wall_dist_m[nr, nc])
                    if nwd >= 0.58:
                        cand = (dr * dr + dc * dc, -nwd, grid_map.rc_to_world(nr, nc))
                        if best is None or cand < best:
                            best = cand
        return best[2] if best is not None else pt

    def _append_segment(
        self,
        segments: List[dict],
        grid_map: CoverageGridMap,
        start_pt: Point2D,
        end_pt: Point2D,
        kind: str,
        cell_id: int = 0,
    ) -> None:
        dist = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
        if dist <= 0.04:
            return
        rev = kind == 'SHIFT' and should_reverse_dead_end(
            grid_map, start_pt, end_pt, min_dist=0.04, max_dist=2.5
        )
        segments.append({
            'start': start_pt,
            'end': end_pt,
            'kind': kind,
            'reverse': rev,
            'cell_id': cell_id,
        })

    def plan(
        self,
        occ_arr: np.ndarray,
        res: float,
        ox: float,
        oy: float,
        start_pose: Tuple[float, float, float],
    ) -> Tuple[Optional[CoverageGridMap], List[dict], dict]:
        """Build reachable floor masks, run BCD decomposition, and connect cells via Dijkstra."""
        mh, mw = occ_arr.shape
        raw_occ = (occ_arr >= 50) | (occ_arr < 0)

        sc = max(0, min(mw - 1, int(round((start_pose[0] - ox) / res - 0.5))))
        sr = max(0, min(mh - 1, int(round((start_pose[1] - oy) / res - 0.5))))
        if raw_occ[sr, sc]:
            sr, sc = nearest_true(sr, sc, ~raw_occ)

        # Isolate reachable interior floor without spilling into exterior unknown void.
        reach1 = bfs_reach(~dilate_circle(raw_occ, 1), sr, sc)
        cleanable = (occ_arr == 0) & dilate_circle(reach1, 1)
        if int(cleanable.sum()) == 0:
            return None, [], {'error': 'empty_cleanable'}

        clean_blocked = ~cleanable
        wall_dist_m = chamfer_dist_m(clean_blocked, res)
        nav_clear = self.robot_width * 0.5 + 0.09
        safe_mask = bfs_reach(wall_dist_m >= nav_clear, sr, sc)
        if int(safe_mask.sum()) == 0:
            safe_mask = bfs_reach(wall_dist_m >= (self.robot_width * 0.5 + 0.01), sr, sc)
        cost_map = 1.0 + np.maximum(0.0, (0.60 - wall_dist_m) * 10.0)

        grid_map = CoverageGridMap(
            origin=(ox, oy),
            res=res,
            shape=(mh, mw),
            robot_width=self.robot_width,
            raw_occ=raw_occ,
            cleanable_mask=cleanable,
            clean_blocked=clean_blocked,
            wall_dist_m=wall_dist_m,
            nav_mask=safe_mask,
            cost_map=cost_map,
        )

        jump_px = max(6, int(round(0.40 / res)))
        raw_cells = bcd_split(safe_mask, jump_px=jump_px)
        min_area = max(35, int(round(0.10 / (res * res))))
        cells = [
            c for c in raw_cells
            if len(c['cols']) >= 3 and sum(b - a + 1 for a, b in c['cols'].values()) >= min_area
        ]

        cell_plans = []
        for c in cells:
            strokes = self.build_cell_strokes(grid_map, c)
            if strokes:
                cell_plans.append({'id': c['id'], 'strokes': strokes})

        if not cell_plans:
            return grid_map, [], {'error': 'no_cells', 'cleanable_count': int(cleanable.sum())}

        # Nearest-cell greedy chaining via multi-goal Dijkstra using safe inward standoffs.
        segments: List[dict] = []
        remaining = list(cell_plans)
        cur_pt: Point2D = (start_pose[0], start_pose[1])
        while remaining:
            nav_start = cur_pt
            if grid_map.wall_dist_at(cur_pt[0], cur_pt[1]) < 0.56:
                st = self.inward_standoff(grid_map, cur_pt)
                if math.hypot(st[0] - cur_pt[0], st[1] - cur_pt[1]) > 0.05:
                    self._append_segment(segments, grid_map, cur_pt, st, 'SHIFT', 0)
                    nav_start = st

            goals: List[Point2D] = []
            meta: List[Tuple[int, bool]] = []
            for idx, cp in enumerate(remaining):
                e_fwd = cp['strokes'][0][0]
                e_rev = cp['strokes'][-1][1]
                goals.append(self.inward_standoff(grid_map, e_fwd))
                meta.append((idx, False))
                goals.append(self.inward_standoff(grid_map, e_rev))
                meta.append((idx, True))

            g_idx, pts, _ = self.dijkstra_to_any(grid_map, nav_start, goals, grid_map.nav_mask)
            if g_idx is None or pts is None:
                break
            idx, rev_cell = meta[g_idx]
            cp = remaining.pop(idx)
            strokes = (
                [(e, s, k) for s, e, k in reversed(cp['strokes'])]
                if rev_cell
                else cp['strokes']
            )
            p_prev = nav_start
            for pt in pts:
                self._append_segment(segments, grid_map, p_prev, pt, 'TRANSIT', cp['id'])
                p_prev = pt
            entry = strokes[0][0]
            if math.hypot(entry[0] - p_prev[0], entry[1] - p_prev[1]) > 0.04:
                self._append_segment(segments, grid_map, p_prev, entry, 'SHIFT', cp['id'])
            for s_pt, e_pt, kind in strokes:
                self._append_segment(segments, grid_map, s_pt, e_pt, kind, cp['id'])
            cur_pt = strokes[-1][1]

        stats = {
            'n_cells': len(cell_plans),
            'n_raw_cells': len(raw_cells),
            'cleanable_count': int(cleanable.sum()),
        }
        return grid_map, segments, stats

    def plan_connector_segments(
        self,
        grid_map: CoverageGridMap,
        current_xy: Point2D,
        goal_xy: Point2D,
        kind: str = 'RETURN',
        cell_id: int = -1,
        temp_occ: Optional[np.ndarray] = None,
        wp_tol: float = 0.14,
    ) -> List[dict]:
        """Plan collision-free Dijkstra segments from current_xy to goal_xy with wall standoff."""
        if math.hypot(goal_xy[0] - current_xy[0], goal_xy[1] - current_xy[1]) <= wp_tol:
            return []

        segments: List[dict] = []
        nav_start = current_xy
        if grid_map.wall_dist_at(current_xy[0], current_xy[1]) < 0.56:
            st = self.inward_standoff(grid_map, current_xy)
            if math.hypot(st[0] - current_xy[0], st[1] - current_xy[1]) > 0.05:
                self._append_segment(segments, grid_map, current_xy, st, 'SHIFT', cell_id)
                nav_start = st

        nav_goal = (
            self.inward_standoff(grid_map, goal_xy)
            if grid_map.wall_dist_at(goal_xy[0], goal_xy[1]) < 0.56
            else goal_xy
        )

        pts = None
        if temp_occ is not None:
            dyn_nav = grid_map.nav_mask & (~temp_occ)
            if np.any(dyn_nav):
                _, pts, _ = self.dijkstra_to_any(grid_map, nav_start, [nav_goal], dyn_nav)
        if pts is None:
            _, pts, _ = self.dijkstra_to_any(grid_map, nav_start, [nav_goal], grid_map.nav_mask)
        if pts is None:
            return []

        p_prev = nav_start
        for pt in pts:
            self._append_segment(segments, grid_map, p_prev, pt, kind, cell_id)
            p_prev = pt
        if math.hypot(goal_xy[0] - p_prev[0], goal_xy[1] - p_prev[1]) > 0.04:
            self._append_segment(segments, grid_map, p_prev, goal_xy, kind, cell_id)
        return segments

    def plan_return_path(
        self,
        grid_map: CoverageGridMap,
        current_xy: Point2D,
        home_xy: Point2D,
        temp_occ: Optional[np.ndarray] = None,
        wp_tol: float = 0.14,
    ) -> List[dict]:
        """Plan collision-free Dijkstra return segments from current_xy back to home_xy."""
        return self.plan_connector_segments(
            grid_map=grid_map,
            current_xy=current_xy,
            goal_xy=home_xy,
            kind='RETURN',
            cell_id=-1,
            temp_occ=temp_occ,
            wp_tol=wp_tol,
        )
