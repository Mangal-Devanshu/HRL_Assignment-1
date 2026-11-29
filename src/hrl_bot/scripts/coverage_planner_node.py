#!/usr/bin/env python3
from collections import deque
import heapq
import math
import os

import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)

from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import LaserScan, PointCloud2, Range
from std_msgs.msg import String
import tf2_ros


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def _dilate_circle(mask: np.ndarray, rad_px: int) -> np.ndarray:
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


def _bfs_reach(walkable: np.ndarray, sr: int, sc: int) -> np.ndarray:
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


def _chamfer_dist_m(blocked: np.ndarray, res: float) -> np.ndarray:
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


def _runs_1d(arr: np.ndarray):
    runs = []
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


def _nearest_true(r: int, c: int, mask: np.ndarray):
    if mask[r, c]:
        return r, c
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return r, c
    d2 = (ys - r) ** 2 + (xs - c) ** 2
    idx = int(np.argmin(d2))
    return int(ys[idx]), int(xs[idx])


def _los_clear(p0, p1, nav_mask: np.ndarray) -> bool:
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


def _bcd_split(safe_mask: np.ndarray, jump_px: int):
    """Split safe free space into monotone boustrophedon cells along X columns."""
    h, w = safe_mask.shape
    active, done, next_id = [], [], 0
    for c in range(w):
        runs = _runs_1d(safe_mask[:, c])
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


class CoveragePlannerNode(Node):
    """Map-general sensor-driven boustrophedon coverage planner & reactive follower."""

    def __init__(self):
        super().__init__('coverage_planner_node')

        default_cfg = os.path.join(
            get_package_share_directory('hrl_bot'), 'config', 'coverage.yaml'
        )
        self.declare_parameter('coverage_file', default_cfg)
        cfg = self._load_yaml(self.get_parameter('coverage_file').value)

        self.declare_parameter('overlap', float(cfg.get('overlap', 0.10)))
        self.declare_parameter('wall_clearance', float(cfg.get('wall_clearance', 0.10)))
        self.declare_parameter('robot_width', float(cfg.get('robot_width', 0.62)))
        self.declare_parameter('robot_front', float(cfg.get('robot_front', 0.45)))
        self.declare_parameter('robot_rear', float(cfg.get('robot_rear', 0.15)))
        self.declare_parameter('end_turn_margin', float(cfg.get('end_turn_margin', 0.66)))
        self.declare_parameter('cruise_speed', float(cfg.get('cruise_speed', 0.35)))
        self.declare_parameter('turn_speed', float(cfg.get('turn_speed', 0.65)))
        self.declare_parameter('lookahead_dist', float(cfg.get('lookahead_dist', 0.70)))
        self.declare_parameter('waypoint_tolerance', float(cfg.get('waypoint_tolerance', 0.14)))
        self.declare_parameter('obs_detect_dist', float(cfg.get('obs_detect_dist', 0.85)))
        self.declare_parameter('obs_cone_half_rad', float(cfg.get('obs_cone_half_rad', 0.35)))
        self.declare_parameter('us_stop_dist', float(cfg.get('us_stop_dist', 0.14)))
        self.declare_parameter('bypass_margin', float(cfg.get('bypass_margin', 0.28)))
        self.declare_parameter('wall_repel_gain', float(cfg.get('wall_repel_gain', 3.0)))
        self.declare_parameter('revisit_travel_m', float(cfg.get('revisit_travel_m', 0.75)))
        self.declare_parameter('depth_topic', '/camera/points_filtered')
        self.declare_parameter('obs_wait_sec', float(cfg.get('obs_wait_sec', 1.2)))

        self.robot_width = float(self.get_parameter('robot_width').value)
        self.robot_front = float(self.get_parameter('robot_front').value)
        self.robot_rear = float(self.get_parameter('robot_rear').value)
        self.overlap = float(self.get_parameter('overlap').value)
        self.wall_clearance = float(self.get_parameter('wall_clearance').value)
        self.end_turn_margin = float(self.get_parameter('end_turn_margin').value)
        self.cruise_speed = float(self.get_parameter('cruise_speed').value)
        self.turn_speed = float(self.get_parameter('turn_speed').value)
        self.lookahead_dist = float(self.get_parameter('lookahead_dist').value)
        self.wp_tol = float(self.get_parameter('waypoint_tolerance').value)
        self.obs_detect_dist = float(self.get_parameter('obs_detect_dist').value)
        self.obs_cone_half = float(self.get_parameter('obs_cone_half_rad').value)
        self.us_stop_dist = float(self.get_parameter('us_stop_dist').value)
        self.bypass_margin = float(self.get_parameter('bypass_margin').value)
        self.wall_repel_gain = float(self.get_parameter('wall_repel_gain').value)
        self.revisit_travel_m = float(self.get_parameter('revisit_travel_m').value)
        self.obs_wait_sec = float(self.get_parameter('obs_wait_sec').value)

        # Sensor & pose state
        self.latest_scan = None
        self.latest_depth_pts = None   # (N, 2) in sensor frame
        self.latest_depth_frame = 'camera_link'
        self.latest_depth_time = -1.0
        self.map_msg = None
        self.amcl_pose = None
        self.odom_pose = None
        self.us_front = {'front_left': math.inf, 'front_right': math.inf}
        self.us_rear = {'rear_left': math.inf, 'rear_right': math.inf}
        self._sensor_tf_cache = {}

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Map & planning state
        self.planned = False
        self.finished = False
        self.segments = []
        self.seg_idx = 0
        self.detour_queue = []

        self.grid_origin = (0.0, 0.0)
        self.grid_res = float(cfg.get('grid_resolution', 0.05))
        self.grid_shape = (0, 0)
        self.raw_occ = None
        self.clean_blocked = None
        self.cleanable_mask = None
        self.wall_dist_m = None
        self.nav_mask = None
        self.cost_map = None
        self.temp_occ = None
        self.temp_occ_expiry = None
        self.visit_count = None
        self.last_visit_travel = None
        self.prev_pose_xy = None
        self.cumulative_travel = 0.0
        self._tick_counter = 0
        self._obs_pause_start = None
        self._uturn_dir = None

        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        cloud_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.create_subscription(OccupancyGrid, '/map', self._on_map, map_qos)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(
            PointCloud2, self.get_parameter('depth_topic').value, self._on_depth_cloud, cloud_qos
        )
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._on_amcl, 10)
        self.create_subscription(Odometry, '/odometry/filtered', self._on_odom, 10)
        for s in ('front_left', 'front_right', 'rear_left', 'rear_right'):
            self.create_subscription(
                Range, f'/us/{s}/range', lambda msg, k=s: self._on_us(k, msg), 10
            )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.path_pub = self.create_publisher(Path, '/coverage/plan', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/coverage_grid', 10)
        self.metrics_pub = self.create_publisher(String, '/coverage/metrics', 10)

        self.timer = self.create_timer(0.1, self._control_tick)
        self.get_logger().info('Dynamic coverage planner waiting for /map, /scan, and localization...')

    def _load_yaml(self, path: str) -> dict:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_map(self, msg: OccupancyGrid):
        self.map_msg = msg

    def _on_scan(self, msg: LaserScan):
        self.latest_scan = msg

    def _on_depth_cloud(self, msg: PointCloud2):
        step_floats = max(3, int(msg.point_step // 4))
        n_pts = int(msg.width) * int(msg.height)
        if n_pts == 0 or not msg.data:
            self.latest_depth_pts = None
            return
        endian = '>' if msg.is_bigendian else '<'
        arr = np.frombuffer(msg.data, dtype=np.dtype(f'{endian}f4'))
        if len(arr) < n_pts * step_floats:
            return
        xyz = arr[: n_pts * step_floats].reshape((n_pts, step_floats))[:, :3]
        # Reject non-finite returns and depth_points_node's 3.4m synthetic horizon-clearing ring
        valid = (
            np.isfinite(xyz).all(axis=1)
            & (xyz[:, 0] >= 0.15)
            & (xyz[:, 0] <= min(2.2, self.obs_detect_dist + 0.90))
        )
        pts = xyz[valid, :2]
        self.latest_depth_pts = pts[::2].copy() if len(pts) > 250 else pts.copy()
        self.latest_depth_frame = getattr(msg.header, 'frame_id', '') or 'camera_link'
        self.latest_depth_time = self._now_sec()

    def _on_amcl(self, msg: PoseWithCovarianceStamped):
        p = msg.pose.pose.position
        self.amcl_pose = (float(p.x), float(p.y), yaw_from_quat(msg.pose.pose.orientation))

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose.position
        self.odom_pose = (float(p.x), float(p.y), yaw_from_quat(msg.pose.pose.orientation))

    def _on_us(self, key: str, msg: Range):
        if math.isfinite(msg.range):
            if key.startswith('front'):
                self.us_front[key] = float(msg.range)
            else:
                self.us_rear[key] = float(msg.range)

    def _get_robot_pose(self):
        try:
            tf = self.tf_buffer.lookup_transform(
                'map', 'base_footprint', rclpy.time.Time()
            )
            t = tf.transform.translation
            r = tf.transform.rotation
            return (float(t.x), float(t.y), yaw_from_quat(r))
        except Exception:
            return self.amcl_pose

    def _get_sensor_offset(self, frame_id: str):
        """Return (tx, ty, tyaw) of sensor frame in base_footprint, using TF with static fallback."""
        fid = (frame_id or '').lstrip('/')
        if fid in self._sensor_tf_cache:
            return self._sensor_tf_cache[fid]
        if fid:
            try:
                tf = self.tf_buffer.lookup_transform(
                    'base_footprint', fid, rclpy.time.Time()
                )
                res = (
                    float(tf.transform.translation.x),
                    float(tf.transform.translation.y),
                    yaw_from_quat(tf.transform.rotation),
                )
                self._sensor_tf_cache[fid] = res
                return res
            except Exception:
                pass
        low = fid.lower()
        if 'camera' in low:
            return (self.robot_front + 0.015, 0.0, 0.0)
        if 'lidar' in low or 'laser' in low:
            return (0.30, 0.0, 0.0)
        return (0.0, 0.0, 0.0)

    def _world_to_rc(self, x: float, y: float):
        mh, mw = self.grid_shape
        ox, oy = self.grid_origin
        res = self.grid_res
        c = int(round((x - ox) / res - 0.5))
        r = int(round((y - oy) / res - 0.5))
        return max(0, min(mh - 1, r)), max(0, min(mw - 1, c))

    def _rc_to_world(self, r: int, c: int):
        ox, oy = self.grid_origin
        res = self.grid_res
        return ox + (c + 0.5) * res, oy + (r + 0.5) * res

    def _wall_dist_at(self, x: float, y: float) -> float:
        r, c = self._world_to_rc(x, y)
        return float(self.wall_dist_m[r, c])

    def _wall_ahead_clear_m(self, x: float, y: float, dx: float, dy: float, max_scan: float, check_band: bool = True) -> float:
        mh, mw = self.grid_shape
        ox, oy = self.grid_origin
        res = self.grid_res
        px, py = -dy, dx
        if check_band:
            band_edge = self.robot_width * 0.5 + 0.04
            lat_offs = (0.0, -0.18, 0.18, -band_edge, band_edge)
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

    def _build_cell_strokes(self, cell):
        """Plan boustrophedon strokes inside a decomposed BCD cell."""
        mh, mw = self.grid_shape
        ox, oy = self.grid_origin
        res = self.grid_res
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
            row_runs = [_runs_1d(mask[r, :]) for r in range(rmin, rmax + 1)]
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
                runs = _runs_1d(np.any(sl, axis=0))
            else:
                sl = mask[:, max(p0_all, p_idx - 1) : min(p1_all + 1, p_idx + 2)]
                runs = _runs_1d(np.any(sl, axis=1))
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
                d_neg = self._wall_ahead_clear_m(x0, y0, -axis_dir[0], -axis_dir[1], turn_margin)
                if d_neg < turn_margin:
                    aw0 += (turn_margin - d_neg)
                d_pos = self._wall_ahead_clear_m(x1, y1, axis_dir[0], axis_dir[1], turn_margin)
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
        strokes = []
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

    def _dijkstra_to_any(self, start_xy, goals_xy, nav_mask: np.ndarray):
        """Run one Dijkstra pass from start_xy; return (goal_idx, smoothed_pts, cost_m)."""
        mh, mw = nav_mask.shape
        sr, sc = _nearest_true(*self._world_to_rc(start_xy[0], start_xy[1]), nav_mask)
        goal_rc_map = {}
        for g_idx, gxy in enumerate(goals_xy):
            gr, gc = _nearest_true(*self._world_to_rc(gxy[0], gxy[1]), nav_mask)
            goal_rc_map.setdefault((gr, gc), []).append((g_idx, gxy))

        if (sr, sc) in goal_rc_map:
            g_idx, gxy = goal_rc_map[(sr, sc)][0]
            pts = [gxy] if math.hypot(gxy[0] - start_xy[0], gxy[1] - start_xy[1]) > 0.04 else []
            return g_idx, pts, 0.0

        pq = [(0.0, sr, sc)]
        g_score = {(sr, sc): 0.0}
        parent = {}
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
                ng = g + step * float(self.cost_map[nr, nc])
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
                if _los_clear(path_rc[idx], path_rc[k], nav_mask):
                    furthest = k
                    break
            smoothed.append(path_rc[furthest])
            idx = furthest

        pts = [self._rc_to_world(r, c) for r, c in smoothed[1:]]
        if pts:
            pts[-1] = gxy
        else:
            pts = [gxy]
        return g_idx, pts, g_score[hit] * self.grid_res

    def _inward_standoff(self, pt):
        """If pt is <0.56m from a wall, find nearest safe cell >=0.58m inward for nose-safe turns."""
        if self._wall_dist_at(pt[0], pt[1]) >= 0.56:
            return pt
        sr, sc = self._world_to_rc(pt[0], pt[1])
        mh, mw = self.grid_shape
        best = None
        max_r = int(round(0.95 / self.grid_res))
        for dr in range(-max_r, max_r + 1):
            for dc in range(-max_r, max_r + 1):
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < mh and 0 <= nc < mw and self.nav_mask[nr, nc]:
                    nwd = float(self.wall_dist_m[nr, nc])
                    if nwd >= 0.58:
                        cand = (dr * dr + dc * dc, -nwd, self._rc_to_world(nr, nc))
                        if best is None or cand < best:
                            best = cand
        return best[2] if best is not None else pt

    def _add_segment(self, start_pt, end_pt, kind: str, cell_id: int = 0):
        dist = math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1])
        if dist <= 0.04:
            return
        ux = (end_pt[0] - start_pt[0]) / dist
        uy = (end_pt[1] - start_pt[1]) / dist
        # Back outward onto SHIFT legs ending directly against a dead-end wall (<0.58m ahead, more room behind)
        d_ahead = self._wall_ahead_clear_m(end_pt[0], end_pt[1], ux, uy, 0.62, check_band=False)
        d_behind = self._wall_ahead_clear_m(end_pt[0], end_pt[1], -ux, -uy, 0.80, check_band=False)
        rev = (
            kind == 'SHIFT'
            and dist < 2.5
            and d_ahead < 0.58
            and d_behind > d_ahead + 0.05
        )
        self.segments.append({
            'start': start_pt,
            'end': end_pt,
            'kind': kind,
            'reverse': rev,
            'cell_id': cell_id,
        })

    def _measure_and_plan(self, pose) -> bool:
        """Build reachable floor masks, run BCD decomposition, and connect cells with A*/Dijkstra."""
        m = self.map_msg
        res = float(m.info.resolution)
        ox, oy = float(m.info.origin.position.x), float(m.info.origin.position.y)
        mw, mh = int(m.info.width), int(m.info.height)
        occ_arr = np.array(m.data, dtype=np.int16).reshape((mh, mw))

        self.grid_origin = (ox, oy)
        self.grid_res = res
        self.grid_shape = (mh, mw)

        raw_occ = (occ_arr >= 50) | (occ_arr < 0)
        self.raw_occ = raw_occ
        sr, sc = self._world_to_rc(pose[0], pose[1])
        if raw_occ[sr, sc]:
            sr, sc = _nearest_true(sr, sc, ~raw_occ)

        # Isolate reachable interior floor without spilling into exterior white Void
        reach1 = _bfs_reach(~_dilate_circle(raw_occ, 1), sr, sc)
        cleanable = (occ_arr == 0) & _dilate_circle(reach1, 1)
        if int(cleanable.sum()) == 0:
            self.get_logger().warn('Empty reachable cleanable area on /map', throttle_duration_sec=3.0)
            return False

        self.cleanable_mask = cleanable
        self.clean_blocked = ~cleanable
        self.wall_dist_m = _chamfer_dist_m(self.clean_blocked, res)

        nav_clear = self.robot_width * 0.5 + 0.09  # 0.40 m body + corner clearance
        safe_mask = _bfs_reach(self.wall_dist_m >= nav_clear, sr, sc)
        if int(safe_mask.sum()) == 0:
            safe_mask = _bfs_reach(self.wall_dist_m >= (self.robot_width * 0.5 + 0.01), sr, sc)
        self.nav_mask = safe_mask
        self.cost_map = 1.0 + np.maximum(0.0, (0.60 - self.wall_dist_m) * 10.0)
        self.temp_occ = np.zeros((mh, mw), dtype=bool)
        self.temp_occ_expiry = np.zeros((mh, mw), dtype=np.float64)

        jump_px = max(6, int(round(0.40 / res)))
        raw_cells = _bcd_split(safe_mask, jump_px=jump_px)
        min_area = max(35, int(round(0.10 / (res * res))))
        cells = [
            c for c in raw_cells
            if len(c['cols']) >= 3 and sum(b - a + 1 for a, b in c['cols'].values()) >= min_area
        ]

        cell_plans = []
        for c in cells:
            strokes = self._build_cell_strokes(c)
            if strokes:
                cell_plans.append({'id': c['id'], 'strokes': strokes})

        if not cell_plans:
            self.get_logger().warn('BCD produced zero coverable cells', throttle_duration_sec=3.0)
            return False

        # Nearest-cell greedy chaining via multi-goal Dijkstra using safe inward standoffs
        self.segments = []
        remaining = list(cell_plans)
        cur_pt = (pose[0], pose[1])
        while remaining:
            nav_start = cur_pt
            if self._wall_dist_at(cur_pt[0], cur_pt[1]) < 0.56:
                st = self._inward_standoff(cur_pt)
                if math.hypot(st[0] - cur_pt[0], st[1] - cur_pt[1]) > 0.05:
                    self._add_segment(cur_pt, st, 'SHIFT', 0)
                    nav_start = st

            goals = []
            meta = []
            for idx, cp in enumerate(remaining):
                e_fwd = cp['strokes'][0][0]
                e_rev = cp['strokes'][-1][1]
                goals.append(self._inward_standoff(e_fwd))
                meta.append((idx, False))
                goals.append(self._inward_standoff(e_rev))
                meta.append((idx, True))
            g_idx, pts, _ = self._dijkstra_to_any(nav_start, goals, self.nav_mask)
            if g_idx is None:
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
                self._add_segment(p_prev, pt, 'TRANSIT', cp['id'])
                p_prev = pt
            entry = strokes[0][0]
            if math.hypot(entry[0] - p_prev[0], entry[1] - p_prev[1]) > 0.04:
                self._add_segment(p_prev, entry, 'SHIFT', cp['id'])
            for s_pt, e_pt, kind in strokes:
                self._add_segment(s_pt, e_pt, kind, cp['id'])
            cur_pt = strokes[-1][1]

        self.visit_count = np.zeros((mh, mw), dtype=np.int32)
        self.last_visit_travel = np.full((mh, mw), -1.0, dtype=np.float32)

        self._publish_plan_path()
        n_lanes = sum(1 for s in self.segments if s['kind'] == 'LANE')
        self.get_logger().info(
            f'Planned dynamic BCD coverage: cells={len(cell_plans)}/{len(raw_cells)} | '
            f'segments={len(self.segments)} (lanes={n_lanes}) | '
            f'cleanable={int(cleanable.sum())} cells ({int(cleanable.sum())*res*res:.1f} m^2)'
        )
        self.planned = True
        return True

    def _publish_plan_path(self):
        path = Path()
        path.header.frame_id = 'map'
        path.header.stamp = self.get_clock().now().to_msg()
        for seg in self.segments:
            for pt in (seg['start'], seg['end']):
                ps = PoseStamped()
                ps.header = path.header
                ps.pose.position.x = float(pt[0])
                ps.pose.position.y = float(pt[1])
                ps.pose.orientation.w = 1.0
                path.poses.append(ps)
        self.path_pub.publish(path)

    def _update_footprint_trace(self, pose):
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

    def _compute_metrics(self):
        cleanable = int(self.cleanable_mask.sum())
        if cleanable == 0:
            return 0.0, 0.0, 0, 0, 0
        covered = int((self.visit_count >= 1).sum())
        overlapped = int((self.visit_count >= 2).sum())
        cov_pct = 100.0 * covered / cleanable
        ovl_pct = (100.0 * overlapped / covered) if covered > 0 else 0.0
        return cov_pct, ovl_pct, covered, overlapped, cleanable

    def _publish_metrics_and_grid(self, state: str):
        cov_pct, ovl_pct, covered, overlapped, cleanable = self._compute_metrics()
        msg = String()
        msg.data = (
            f'state={state} seg={self.seg_idx}/{len(self.segments)} '
            f'coverage={cov_pct:.2f}% ({covered}/{cleanable}) '
            f'overlap={ovl_pct:.2f}% ({overlapped}/{covered})'
        )
        self.metrics_pub.publish(msg)

        mh, mw = self.grid_shape
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.resolution = self.grid_res
        grid.info.width = mw
        grid.info.height = mh
        grid.info.origin.position.x = self.grid_origin[0]
        grid.info.origin.position.y = self.grid_origin[1]
        grid.info.origin.orientation.w = 1.0

        data = np.full((mh, mw), -1, dtype=np.int8)
        data[self.cleanable_mask] = 0
        data[self.visit_count == 1] = 50
        data[self.visit_count >= 2] = 90
        grid.data = data.ravel().tolist()
        self.grid_pub.publish(grid)

    def _collect_sensor_pts_base_and_world(self, pose):
        """Return candidate interior obstacle points (x_base, y_base, wx, wy) from scan + depth."""
        rx, ry, ryaw = pose
        ca_r, sa_r = math.cos(ryaw), math.sin(ryaw)
        pts = []

        scan = self.latest_scan
        if scan is not None:
            lx_s, ly_s, lyaw_s = self._get_sensor_offset(
                getattr(getattr(scan, 'header', None), 'frame_id', '')
            )
            c_s, s_s = math.cos(lyaw_s), math.sin(lyaw_s)
            for i, r in enumerate(scan.ranges):
                if not math.isfinite(r) or r < scan.range_min or r > min(scan.range_max, 2.5):
                    continue
                ang = scan.angle_min + i * scan.angle_increment
                sx, sy = r * math.cos(ang), r * math.sin(ang)
                xb = lx_s + sx * c_s - sy * s_s
                yb = ly_s + sx * s_s + sy * c_s
                wx = rx + xb * ca_r - yb * sa_r
                wy = ry + xb * sa_r + yb * ca_r
                pts.append((xb, yb, wx, wy, False))

        now = self._now_sec()
        if self.latest_depth_pts is not None and (now - self.latest_depth_time) <= 0.6:
            lx_d, ly_d, lyaw_d = self._get_sensor_offset(self.latest_depth_frame)
            c_d, s_d = math.cos(lyaw_d), math.sin(lyaw_d)
            for sx, sy in self.latest_depth_pts:
                xb = lx_d + float(sx) * c_d - float(sy) * s_d
                yb = ly_d + float(sx) * s_d + float(sy) * c_d
                wx = rx + xb * ca_r - yb * sa_r
                wy = ry + xb * sa_r + yb * ca_r
                pts.append((xb, yb, wx, wy, True))

        return pts

    def _detect_obstacle_ahead(self, pose, seg, ignore_temp_occ: bool = False):
        """Detect live unmapped/drifted obstacles or shifted end walls blocking current path."""
        pts = self._collect_sensor_pts_base_and_world(pose)
        if not pts:
            return None

        rx, ry, ryaw = pose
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
            if 0.05 <= along_seg <= 2.20 and self._wall_dist_at(wx, wy) >= 0.18:
                perp_seg = -(wx - rx) * uy + (wy - ry) * ux
                ahead_pts.append((wx, wy, along_seg, perp_seg))

            max_d = depth_detect if is_depth else self.obs_detect_dist
            lat_tol = half_w + (0.04 if is_depth else 0.01)
            # Forward body safety tube; exclude points hugging known /map side walls
            if 0.05 <= xb <= max_d and abs(yb) <= lat_tol:
                if ignore_temp_occ:
                    rr, cc = self._world_to_rc(wx, wy)
                    if self.temp_occ[rr, cc]:
                        continue
                if self._wall_dist_at(wx, wy) >= 0.20:
                    tube_pts.append((wx, wy, xb, yb))

        if len(tube_pts) < 3:
            return None

        # Check if blocking hits form a wide wall spanning the corridor across segment perpendicular axis
        front_along = min((wx - rx) * ux + (wy - ry) * uy for wx, wy, _, _ in tube_pts)
        # Ignore obstacles located well beyond seg['end'] (e.g., mapped walls/shelves we already stop short of)
        if seg.get('kind') == 'LANE' and front_along > max(0.0, rem_along) + 0.25:
            return None
        wall_perps = sorted(
            perp_s for _, _, a_s, perp_s in ahead_pts if abs(a_s - front_along) <= 0.35
        )
        if len(wall_perps) >= 10:
            max_gap = max((b - a for a, b in zip(wall_perps, wall_perps[1:])), default=9.9)
            if (wall_perps[-1] - wall_perps[0]) >= 1.10 and max_gap <= 0.30 and rem_along <= 2.5:
                return ('END_WALL', front_along)

        return ('OBSTACLE', [(wx, wy) for wx, wy, _, _ in tube_pts], front_along)

    def _replan_around_obstacle(self, pose, seg, obs_world_pts, front_along: float):
        """Stamp temporary live obstacle into occupancy mask and plan smoothed A* bypass."""
        now = self._now_sec()
        self.temp_occ[now >= self.temp_occ_expiry] = False

        mh, mw = self.grid_shape
        obs_mask = np.zeros((mh, mw), dtype=bool)
        for wx, wy in obs_world_pts:
            r, c = self._world_to_rc(wx, wy)
            obs_mask[r, c] = True

        # Include any nearby non-wall points in ahead band around the blocking cluster
        rx, ry, _ = pose
        sx, sy = seg['start']
        tx, ty = seg['end']
        seg_len = max(1e-3, math.hypot(tx - sx, ty - sy))
        ux, uy = (tx - sx) / seg_len, (ty - sy) / seg_len
        for _, _, wx, wy, _ in self._collect_sensor_pts_base_and_world(pose):
            along = (wx - rx) * ux + (wy - ry) * uy
            if front_along - 0.10 <= along <= front_along + 0.70 and self._wall_dist_at(wx, wy) >= 0.22:
                r, c = self._world_to_rc(wx, wy)
                obs_mask[r, c] = True

        # Extrude occluded shadow behind sensed front face along seg so A* does not cut early across the box
        obs_front_pts = list(np.argwhere(obs_mask))
        ext_steps = int(round(0.65 / self.grid_res))
        for rr, cc in obs_front_pts:
            p0x, p0y = self._rc_to_world(int(rr), int(cc))
            for k in range(1, ext_steps + 1):
                er, ec = self._world_to_rc(
                    p0x + k * self.grid_res * ux, p0y + k * self.grid_res * uy
                )
                if self.raw_occ[er, ec]:
                    break
                obs_mask[er, ec] = True

        dil_rad = max(1, int(round((self.robot_width * 0.5 + min(0.16, self.bypass_margin * 0.65)) / self.grid_res)))
        inflated = _dilate_circle(obs_mask, dil_rad)
        self.temp_occ |= inflated
        self.temp_occ_expiry[inflated] = now + 22.0

        # Ensure robot's current cell remains a valid start node unless sitting directly on obs_mask
        sr, sc = self._world_to_rc(rx, ry)
        r_clr = 2
        self.temp_occ[max(0, sr - r_clr) : min(mh, sr + r_clr + 1), max(0, sc - r_clr) : min(mw, sc + r_clr + 1)] &= ~self.nav_mask[
            max(0, sr - r_clr) : min(mh, sr + r_clr + 1), max(0, sc - r_clr) : min(mw, sc + r_clr + 1)
        ] | obs_mask[
            max(0, sr - r_clr) : min(mh, sr + r_clr + 1), max(0, sc - r_clr) : min(mw, sc + r_clr + 1)
        ]

        dyn_nav = self.nav_mask & (~self.temp_occ)

        # Candidate resume goals along the remaining segment strictly past the extruded obstacle shadow
        proj_now = (rx - sx) * ux + (ry - sy) * uy
        start_a = proj_now + front_along + 0.65 + self.robot_front + 0.40
        cands = []
        if start_a < seg_len - 0.10:
            a = start_a
            while a < seg_len - 0.05:
                pt = (sx + a * ux, sy + a * uy)
                rr, cc = self._world_to_rc(pt[0], pt[1])
                if dyn_nav[rr, cc]:
                    cands.append(pt)
                a += 0.35
            rr_end, cc_end = self._world_to_rc(tx, ty)
            if dyn_nav[rr_end, cc_end]:
                cands.append((tx, ty))

        if cands:
            g_idx, pts, _ = self._dijkstra_to_any((rx, ry), cands, dyn_nav)
            if g_idx is not None and pts:
                self._queue_detour_pts((rx, ry), pts, cands[g_idx])
                self.get_logger().info(
                    f'Dynamic obstacle ahead -> A* bypass ({len(pts)} pts) back onto seg {self.seg_idx + 1}'
                )
                return

        # If rest of current segment is unreachable (e.g., blocked dead-end), jump to next reachable segment
        nxt_goals, nxt_meta = [], []
        for si in range(self.seg_idx + 1, len(self.segments)):
            ns = self.segments[si]
            for pt in (ns['start'], ns['end']):
                rr, cc = self._world_to_rc(pt[0], pt[1])
                if dyn_nav[rr, cc]:
                    nxt_goals.append(pt)
                    nxt_meta.append((si, pt))
        if nxt_goals:
            g_idx, pts, _ = self._dijkstra_to_any((rx, ry), nxt_goals, dyn_nav)
            if g_idx is not None and pts:
                si, g_pt = nxt_meta[g_idx]
                self.seg_idx = si
                self._queue_detour_pts((rx, ry), pts, g_pt)
                self.get_logger().warn(
                    f'Segment blocked; skipping ahead via A* to segment {si + 1}/{len(self.segments)}'
                )
                return

        self.get_logger().warn('Dynamic obstacle blocks segment with no bypass; skipping segment')
        self.seg_idx += 1

    def _queue_detour_pts(self, start_xy, pts, final_pt):
        self.detour_queue = []
        prev = start_xy
        for i, pt in enumerate(pts):
            is_last = i == len(pts) - 1
            dist = math.hypot(pt[0] - prev[0], pt[1] - prev[1])
            ux = (pt[0] - prev[0]) / max(1e-3, dist)
            uy = (pt[1] - prev[1]) / max(1e-3, dist)
            d_ahead = self._wall_ahead_clear_m(pt[0], pt[1], ux, uy, 0.62, check_band=False)
            d_behind = self._wall_ahead_clear_m(pt[0], pt[1], -ux, -uy, 0.80, check_band=False)
            rev = (
                is_last
                and 0.05 < dist < 2.0
                and d_ahead < 0.58
                and d_behind > d_ahead + 0.05
            )
            self.detour_queue.append({
                'start': prev,
                'pt': pt,
                'kind': 'DETOUR_RETURN' if is_last else 'DETOUR_PASS',
                'reverse': rev,
            })
            prev = pt

    def _side_wall_repulsion(self) -> float:
        """Compute angular bias from LiDAR side/corner clearance (zero outside deadband)."""
        scan = self.latest_scan
        if scan is None:
            return 0.0

        half_w = self.robot_width * 0.5
        min_lat = max(0.15, half_w - 0.05)
        lx_s, ly_s, lyaw_s = self._get_sensor_offset(
            getattr(getattr(scan, 'header', None), 'frame_id', '')
        )
        c_s, s_s = math.cos(lyaw_s), math.sin(lyaw_s)
        left_min, right_min = math.inf, math.inf
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            ang = scan.angle_min + i * scan.angle_increment
            sx, sy = r * math.cos(ang), r * math.sin(ang)
            xb = lx_s + sx * c_s - sy * s_s
            yb = ly_s + sx * s_s + sy * c_s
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

    def _safe_uturn_sign(self, fallback_sign: float) -> float:
        """Pick 180-deg turn direction swinging nose toward the wider side in LiDAR."""
        scan = self.latest_scan
        if scan is None:
            return fallback_sign
        lx_s, ly_s, lyaw_s = self._get_sensor_offset(
            getattr(getattr(scan, 'header', None), 'frame_id', '')
        )
        c_s, s_s = math.cos(lyaw_s), math.sin(lyaw_s)
        left_min, right_min = math.inf, math.inf
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            ang = scan.angle_min + i * scan.angle_increment
            sx, sy = r * math.cos(ang), r * math.sin(ang)
            yb = ly_s + sx * s_s + sy * c_s
            xb = lx_s + sx * c_s - sy * s_s
            if abs(xb) <= 0.25:
                if yb > 0.20:
                    left_min = min(left_min, yb)
                elif yb < -0.20:
                    right_min = min(right_min, -yb)
        if not math.isfinite(left_min) and not math.isfinite(right_min):
            return fallback_sign
        return 1.0 if left_min >= right_min else -1.0

    def _drive_toward(
        self,
        pose,
        start_pt,
        target_pt,
        apply_wall_repulsion: bool,
        reverse: bool = False,
        turn_thresh: float = 0.30,
        tol: float = None,
    ) -> bool:
        """Follow segment using lookahead steering + sensor clearance; True when reached."""
        rx, ry, ryaw = pose
        tx, ty = target_pt
        sx, sy = start_pt
        seg_dx, seg_dy = tx - sx, ty - sy
        seg_len = math.hypot(seg_dx, seg_dy)
        tol_eff = self.wp_tol if tol is None else tol
        dist_to_end = math.hypot(tx - rx, ty - ry)
        if dist_to_end <= tol_eff:
            return True

        if seg_len > 1e-3:
            ux, uy = seg_dx / seg_len, seg_dy / seg_len
            raw_proj = (rx - sx) * ux + (ry - sy) * uy
            perp = abs(-(rx - sx) * uy + (ry - sy) * ux)
            if raw_proj >= seg_len - min(0.05, tol_eff) and perp <= max(tol_eff, 0.16):
                return True
            proj = max(0.0, min(seg_len, raw_proj))
            la = (
                proj + max(0.45, min(self.lookahead_dist, seg_len - proj))
                if raw_proj < seg_len
                else seg_len
            )
            gx, gy = sx + la * ux, sy + la * uy
        else:
            gx, gy = tx, ty

        motion_yaw = math.atan2(gy - ry, gx - rx)
        desired_yaw = wrap_angle(motion_yaw + math.pi) if reverse else motion_yaw
        yaw_err = wrap_angle(desired_yaw - ryaw)

        twist = Twist()
        if abs(yaw_err) > turn_thresh:
            if abs(yaw_err) > 2.2:
                if self._uturn_dir is None:
                    self._uturn_dir = self._safe_uturn_sign(1.0 if yaw_err >= 0.0 else -1.0)
                twist.angular.z = self._uturn_dir * self.turn_speed
            else:
                if abs(yaw_err) <= 1.5:
                    self._uturn_dir = None
                twist.angular.z = max(-self.turn_speed, min(self.turn_speed, 1.4 * yaw_err))
            if (
                reverse
                and abs(yaw_err) <= 2.1
                and dist_to_end > 0.25
                and self._wall_dist_at(rx, ry) < 0.54
                and min(self.us_rear.values()) >= self.us_stop_dist + 0.10
            ):
                twist.linear.x = -0.20
            else:
                twist.linear.x = 0.0
        else:
            self._uturn_dir = None
            repel = self._side_wall_repulsion() if (apply_wall_repulsion and not reverse) else 0.0
            wz = 1.2 * yaw_err + repel
            twist.angular.z = max(-self.turn_speed, min(self.turn_speed, wz))
            speed_cap = min(self.cruise_speed, 0.22) if reverse else self.cruise_speed
            vx = speed_cap * max(0.35, math.cos(yaw_err))
            us_min = min(self.us_rear.values()) if reverse else min(self.us_front.values())
            if us_min < self.us_stop_dist:
                vx = 0.0
            elif us_min < self.us_stop_dist + 0.15:
                vx = min(vx, 0.12)
            twist.linear.x = -vx if reverse else vx

        self.cmd_pub.publish(twist)
        return False

    def _control_tick(self):
        if self.finished:
            return

        pose = self._get_robot_pose()
        if pose is None or self.latest_scan is None or self.map_msg is None:
            self.get_logger().info(
                'Waiting for /map, /scan, and pose...', throttle_duration_sec=5.0
            )
            return

        if not self.planned:
            self._measure_and_plan(pose)
            return

        self._update_footprint_trace(pose)
        self._tick_counter += 1
        if self._tick_counter % 5 == 0:
            self._publish_metrics_and_grid('RUNNING')
        if self._tick_counter % 50 == 0 and self.seg_idx < len(self.segments):
            cov_pct, ovl_pct, covered, _, cleanable = self._compute_metrics()
            self.get_logger().info(
                f'Progress: seg={self.seg_idx + 1}/{len(self.segments)} '
                f'({self.segments[self.seg_idx]["kind"]}) | '
                f'pos=({pose[0]:.2f}, {pose[1]:.2f}) | '
                f'cov={cov_pct:.1f}% ({covered}/{cleanable}) | ovl={ovl_pct:.1f}%'
            )

        if self.seg_idx >= len(self.segments):
            self.cmd_pub.publish(Twist())
            self.finished = True
            cov_pct, ovl_pct, covered, overlapped, cleanable = self._compute_metrics()
            self._publish_metrics_and_grid('COMPLETED')
            self.get_logger().info('=== Corridor Coverage COMPLETED ===')
            self.get_logger().info(f'  Coverage: {cov_pct:.2f}% ({covered}/{cleanable} cells)')
            self.get_logger().info(f'  Overlap:  {ovl_pct:.2f}% ({overlapped}/{covered} covered cells)')
            return

        seg = self.segments[self.seg_idx]

        # Execute active dynamic A* detour first
        if self.detour_queue:
            item = self.detour_queue[0]
            target = item['pt']
            repel = item['kind'] == 'DETOUR_PASS'
            rev = bool(item.get('reverse', False))
            if not rev:
                det_sub = self._detect_obstacle_ahead(
                    pose,
                    {'start': item['start'], 'end': target, 'kind': item['kind']},
                    ignore_temp_occ=True,
                )
                if det_sub is not None and det_sub[0] == 'OBSTACLE':
                    sx, sy = seg['start']
                    tx, ty = seg['end']
                    slen = max(1e-3, math.hypot(tx - sx, ty - sy))
                    ux, uy = (tx - sx) / slen, (ty - sy) / slen
                    fa = min((wx - pose[0]) * ux + (wy - pose[1]) * uy for wx, wy in det_sub[1])
                    self._uturn_dir = None
                    self.cmd_pub.publish(Twist())
                    self._replan_around_obstacle(pose, seg, det_sub[1], max(0.0, fa))
                    return
            det_turn = 0.20 if item['kind'] == 'DETOUR_PASS' else 0.28
            det_reached = self._drive_toward(
                pose, item['start'], target, apply_wall_repulsion=repel, reverse=rev, turn_thresh=det_turn
            )
            if det_reached:
                self._uturn_dir = None
                self.cmd_pub.publish(Twist())
                self.detour_queue.pop(0)
                if not self.detour_queue:
                    self.get_logger().info(
                        f'Resuming seg {self.seg_idx + 1}/{len(self.segments)} ({seg["kind"]})'
                    )
            return

        # Live reactive obstacle / shifted-wall detection on forward segments
        if (
            seg['kind'] in ('LANE', 'TRANSIT')
            and math.hypot(seg['end'][0] - pose[0], seg['end'][1] - pose[1]) > self.wp_tol
        ):
            det = self._detect_obstacle_ahead(pose, seg)
            if det is not None:
                self.cmd_pub.publish(Twist())
                if det[0] == 'END_WALL':
                    self._obs_pause_start = None
                    sx, sy = seg['start']
                    tx, ty = seg['end']
                    slen = max(1e-3, math.hypot(tx - sx, ty - sy))
                    ux, uy = (tx - sx) / slen, (ty - sy) / slen
                    wall_along = (pose[0] - sx) * ux + (pose[1] - sy) * uy + det[1]
                    turn_m = max(self.robot_front + 0.15, min(self.end_turn_margin, 0.62))
                    delta_pull = max(0.0, slen - (wall_along - turn_m))
                    if delta_pull > 0.05 and self.seg_idx + 1 < len(self.segments):
                        nxt = self.segments[self.seg_idx + 1]
                        if nxt['kind'] == 'SHIFT' and math.hypot(nxt['start'][0] - tx, nxt['start'][1] - ty) < 0.25:
                            nxt['start'] = (nxt['start'][0] - delta_pull * ux, nxt['start'][1] - delta_pull * uy)
                            nxt['end'] = (nxt['end'][0] - delta_pull * ux, nxt['end'][1] - delta_pull * uy)
                            if self.seg_idx + 2 < len(self.segments):
                                nxt2 = self.segments[self.seg_idx + 2]
                                if math.hypot(nxt2['start'][0] - (tx), nxt2['start'][1] - nxt['end'][1]) < 0.50:
                                    nxt2['start'] = nxt['end']
                    cov_pct, ovl_pct, covered, _, cleanable = self._compute_metrics()
                    self.get_logger().info(
                        f'Live end wall detected ahead on seg {self.seg_idx + 1}; '
                        f'completing lane | coverage={cov_pct:.1f}% ({covered}/{cleanable})'
                    )
                    self.seg_idx += 1
                    return
                now = self._now_sec()
                if self._obs_pause_start is None:
                    self._obs_pause_start = now
                    return
                if (now - self._obs_pause_start) < self.obs_wait_sec:
                    return
                self._obs_pause_start = None
                self._replan_around_obstacle(pose, seg, det[1], det[2])
                return
            self._obs_pause_start = None

        rev_seg = bool(seg.get('reverse', False))
        reached = self._drive_toward(
            pose,
            seg['start'],
            seg['end'],
            apply_wall_repulsion=(seg['kind'] in ('LANE', 'TRANSIT')),
            reverse=rev_seg,
            turn_thresh=0.45 if seg['kind'] == 'LANE' else 0.28,
        )
        us_dir_min = min(self.us_rear.values()) if rev_seg else min(self.us_front.values())
        dist_rem = math.hypot(seg['end'][0] - pose[0], seg['end'][1] - pose[1])
        if (
            not reached
            and seg['kind'] in ('SHIFT', 'LANE')
            and dist_rem <= (0.18 if seg['kind'] == 'SHIFT' else 0.24)
            and us_dir_min < self.us_stop_dist + 0.02
            and math.hypot(pose[0] - seg['start'][0], pose[1] - seg['start'][1]) >= 0.15
        ):
            reached = True
        if reached:
            self._uturn_dir = None
            self.cmd_pub.publish(Twist())
            cov_pct, ovl_pct, covered, _, cleanable = self._compute_metrics()
            self.get_logger().info(
                f'Finished {seg["kind"]} {self.seg_idx + 1}/{len(self.segments)} '
                f'| coverage={cov_pct:.1f}% ({covered}/{cleanable}) | overlap={ovl_pct:.1f}%'
            )
            self.seg_idx += 1


def main():
    rclpy.init()
    node = CoveragePlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.cmd_pub.publish(Twist())
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
