#!/usr/bin/env python3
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
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import LaserScan, Range
from std_msgs.msg import String
import tf2_ros


def wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(q) -> float:
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class CoveragePlannerNode(Node):
    """Custom sensor-driven boustrophedon coverage planner & reactive lane follower."""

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

        # Sensor & pose state
        self.latest_scan = None
        self.map_msg = None
        self.amcl_pose = None
        self.odom_pose = None
        self.us_front = {'front_left': math.inf, 'front_right': math.inf}
        self.us_rear = {'rear_left': math.inf, 'rear_right': math.inf}

        # TF buffer for smooth map->base_footprint tracking
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # Planning & execution state
        self.planned = False
        self.finished = False
        self.corridor_bounds = None  # (x_min, x_max, y_south, y_north)
        self.y_lane_bounds = None    # (y_lane_min, y_lane_max)
        self.segments = []           # list of dicts: {start, end, kind, y_lane}
        self.seg_idx = 0
        self.detour_queue = []       # temporary detour waypoints before resuming lane

        # Coverage footprint trace grid
        self.grid_origin = (0.0, 0.0)
        self.grid_res = float(cfg.get('grid_resolution', 0.05))
        self.grid_shape = (0, 0)     # (height, width)
        self.cleanable_mask = None
        self.visit_count = None
        self.last_visit_travel = None
        self.prev_pose_xy = None
        self.cumulative_travel = 0.0
        self._tick_counter = 0

        map_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.create_subscription(OccupancyGrid, '/map', self._on_map, map_qos)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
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
        self.get_logger().info('Coverage planner waiting for /map, /scan, and localization...')

    def _load_yaml(self, path: str) -> dict:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    def _on_map(self, msg: OccupancyGrid):
        self.map_msg = msg

    def _on_scan(self, msg: LaserScan):
        self.latest_scan = msg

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

    def _measure_corridor_and_plan(self, pose):
        """Compute corridor bounds from live LiDAR + /map, then generate boustrophedon lanes."""
        rx, ry, ryaw = pose
        scan = self.latest_scan
        north_ys, south_ys, west_xs = [], [], []

        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            ang = scan.angle_min + i * scan.angle_increment
            wx = rx + r * math.cos(ryaw + ang)
            wy = ry + r * math.sin(ryaw + ang)
            # Sample nearby side corridor walls (within +-2.0 m along X)
            if abs(wx - rx) <= 2.0:
                if wy > ry + 0.45:
                    north_ys.append(wy)
                elif wy < ry - 0.45:
                    south_ys.append(wy)
            # Sample rear/west wall directly if within sensor range
            if abs(wy - ry) <= 0.35 and wx < rx - 0.3:
                west_xs.append(wx)

        if len(north_ys) < 3 or len(south_ys) < 3:
            self.get_logger().warn(
                'Insufficient side LiDAR returns to measure corridor width yet',
                throttle_duration_sec=3.0,
            )
            return False

        # Outer wall boundaries via 80th/20th percentiles to reject inner bumps
        y_north = float(np.percentile(north_ys, 80))
        y_south = float(np.percentile(south_ys, 20))
        corridor_width = y_north - y_south
        if corridor_width <= self.robot_width + 2.0 * self.wall_clearance:
            self.get_logger().warn(
                f'Measured corridor width {corridor_width:.2f}m too narrow for robot'
            )
            return False

        # Determine longitudinal X bounds from /map free cells & sensor measurement
        m = self.map_msg
        res = m.info.resolution
        ox, oy = m.info.origin.position.x, m.info.origin.position.y
        mw, mh = m.info.width, m.info.height
        occ_arr = np.array(m.data, dtype=np.int16).reshape((mh, mw))

        free_ys, free_xs = np.where(occ_arr == 0)
        if len(free_xs) == 0:
            return False
        corridor_row_mask = (
            (oy + (np.arange(mh) + 0.5) * res >= y_south + 0.25)
            & (oy + (np.arange(mh) + 0.5) * res <= y_north - 0.25)
        )
        occ_ys, occ_xs = np.where((occ_arr >= 50) & corridor_row_mask[:, None])
        occ_world_xs = ox + (occ_xs + 0.5) * res
        left_occ = occ_world_xs[occ_world_xs < rx - 0.3]
        right_occ = occ_world_xs[occ_world_xs > rx + 7.0]
        map_x_min = (
            float(left_occ.max() + res * 0.5)
            if len(left_occ)
            else float(ox + free_xs.min() * res)
        )
        map_x_max = (
            float(right_occ.min() - res * 0.5)
            if len(right_occ)
            else float(ox + (free_xs.max() + 1) * res)
        )

        x_min = float(np.median(west_xs)) if len(west_xs) >= 3 else map_x_min
        x_max = map_x_max

        self.corridor_bounds = (x_min, x_max, y_south, y_north)

        # Compute lane geometry from robot width, measured corridor width, and overlap
        lane_shift = max(0.10, self.robot_width * (1.0 - self.overlap))
        y_lane_min = y_south + self.robot_width * 0.5 + self.wall_clearance
        y_lane_max = y_north - self.robot_width * 0.5 - self.wall_clearance
        self.y_lane_bounds = (y_lane_min, y_lane_max)

        span = max(0.0, y_lane_max - y_lane_min)
        n_lanes = max(3, int(math.ceil(span / lane_shift)) + 1)
        lane_ys = np.linspace(y_lane_min, y_lane_max, n_lanes).tolist()
        actual_shift = (y_lane_max - y_lane_min) / max(1, n_lanes - 1)
        actual_overlap = 1.0 - (actual_shift / self.robot_width)

        x_start = x_min + self.end_turn_margin
        x_end = x_max - self.end_turn_margin

        # Build alternating boustrophedon segments; outward shifts reverse so the +0.45m nose faces centerline
        y_mid = 0.5 * (y_south + y_north)
        self.segments = []
        if abs(x_start - rx) > 0.05:
            rev_init_x = abs(wrap_angle(math.atan2(0.0, x_start - rx) - ryaw)) > 1.57
            self.segments.append({
                'start': (rx, ry),
                'end': (x_start, ry),
                'kind': 'SHIFT',
                'y_lane': ry,
                'reverse': rev_init_x,
            })
        self.segments.append({
            'start': (x_start, ry),
            'end': (x_start, lane_ys[0]),
            'kind': 'SHIFT',
            'y_lane': lane_ys[0],
            'reverse': abs(lane_ys[0] - y_mid) > abs(ry - y_mid),
        })
        for idx, yl in enumerate(lane_ys):
            if idx % 2 == 0:
                a_pt, b_pt = (x_start, yl), (x_end, yl)
            else:
                a_pt, b_pt = (x_end, yl), (x_start, yl)
            self.segments.append({
                'start': a_pt,
                'end': b_pt,
                'kind': 'LANE',
                'y_lane': yl,
                'reverse': False,
            })
            if idx + 1 < len(lane_ys):
                next_yl = lane_ys[idx + 1]
                self.segments.append({
                    'start': b_pt,
                    'end': (b_pt[0], next_yl),
                    'kind': 'SHIFT',
                    'y_lane': next_yl,
                    'reverse': abs(next_yl - y_mid) > abs(yl - y_mid),
                })

        # Initialize occupancy-grid footprint trace over free corridor cells
        self.grid_origin = (ox, oy)
        self.grid_res = res
        self.grid_shape = (mh, mw)
        gx = ox + (np.arange(mw) + 0.5) * res
        gy = oy + (np.arange(mh) + 0.5) * res
        gxx, gyy = np.meshgrid(gx, gy)
        in_corridor = (
            (gxx >= x_min) & (gxx <= x_max) & (gyy >= y_south) & (gyy <= y_north)
        )
        self.cleanable_mask = (occ_arr == 0) & in_corridor
        self.visit_count = np.zeros((mh, mw), dtype=np.int32)
        self.last_visit_travel = np.full((mh, mw), -1.0, dtype=np.float32)

        self._publish_plan_path()
        self.get_logger().info(
            f'Measured corridor: width={corridor_width:.2f}m '
            f'(y=[{y_south:.2f}, {y_north:.2f}], x=[{x_min:.2f}, {x_max:.2f}]) | '
            f'robot_width={self.robot_width:.2f}m | lanes={n_lanes} | '
            f'lane_shift={actual_shift:.3f}m (eff_overlap={actual_overlap*100:.1f}%) | '
            f'lane_ys={[round(v, 3) for v in lane_ys]}'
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
        dx = xx - rx
        dy = yy - ry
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

    def _detect_interior_obstacle_ahead(self, pose, seg):
        """Detect interior obstacles or an unaligned full-width corridor end wall ahead."""
        scan = self.latest_scan
        if scan is None or self.corridor_bounds is None:
            return None

        rx, ry, ryaw = pose
        x_min, x_max, y_south, y_north = self.corridor_bounds
        lane_dir_x = 1.0 if seg['end'][0] >= seg['start'][0] else -1.0
        y_lane = seg['y_lane']
        half_w = self.robot_width * 0.5

        all_pts = []
        tube_pts = []
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            ang = scan.angle_min + i * scan.angle_increment
            x_loc = r * math.cos(ang)
            y_loc = r * math.sin(ang)
            wx = rx + r * math.cos(ryaw + ang)
            wy = ry + r * math.sin(ryaw + ang)

            if not (y_south + 0.18 <= wy <= y_north - 0.18):
                continue
            along = (wx - rx) * lane_dir_x
            if not (0.10 <= along <= 2.20):
                continue
            all_pts.append((wx, wy, along))

            # Robot-frame forward safety tube excluding side-wall drift margin
            if (
                0.05 <= x_loc <= self.obs_detect_dist
                and abs(y_loc) <= (half_w + 0.01)
                and (y_south + 0.20 <= wy <= y_north - 0.20)
            ):
                tube_pts.append((wx, wy, along))

        if len(tube_pts) < 3:
            return None

        # Check if hits near the blocking front face span the corridor continuously (no open bypass gap) -> end wall
        tube_xs = [wx for wx, _, _ in tube_pts]
        front_x = min(tube_xs) if lane_dir_x > 0.0 else max(tube_xs)
        front_along = min(along for _, _, along in tube_pts)
        wall_ys = sorted(
            wy for wx, wy, _ in all_pts
            if abs(wx - front_x) <= 0.35 and (y_south + 0.22 <= wy <= y_north - 0.22)
        )
        corridor_width = y_north - y_south
        max_gap = max((b - a for a, b in zip(wall_ys, wall_ys[1:])), default=corridor_width)
        if (
            len(wall_ys) >= 10
            and (wall_ys[-1] - wall_ys[0]) >= 0.60 * corridor_width
            and max_gap <= 0.30
        ):
            return ('END_WALL', min(tube_xs), max(tube_xs), lane_dir_x)

        # Cluster only points belonging to the blocking object at front_along
        cluster_pts_x, cluster_pts_y = [], []
        for wx, wy, along in all_pts:
            if not (front_along - 0.10 <= along <= front_along + 0.70):
                continue
            if (
                (x_min + 0.35 <= wx <= x_max - 0.35)
                and (y_south + 0.26 <= wy <= y_north - 0.26)
                and abs(wy - y_lane) <= (half_w + 0.15)
            ):
                cluster_pts_x.append(wx)
                cluster_pts_y.append(wy)

        if not cluster_pts_x:
            return None

        obs_xmin, obs_xmax = min(cluster_pts_x), max(cluster_pts_x)
        obs_front = obs_xmin if lane_dir_x > 0.0 else obs_xmax
        if not (x_min + 0.35 <= obs_front <= x_max - 0.35):
            return None

        return ('OBSTACLE', obs_xmin, obs_xmax, min(cluster_pts_y), max(cluster_pts_y), lane_dir_x)

    def _snap_lane_to_end_wall(self, pose, seg, obs_xmin: float, obs_xmax: float, lane_dir_x: float) -> bool:
        """Align corridor end bounds to live end-wall scan; return True if lane is complete."""
        x_min, x_max, y_south, y_north = self.corridor_bounds
        if lane_dir_x > 0.0:
            stop_x = obs_xmin - self.end_turn_margin
            old_x = seg['end'][0]
            if stop_x < old_x - 0.05:
                self.corridor_bounds = (x_min, obs_xmin, y_south, y_north)
                for s in self.segments[self.seg_idx:]:
                    if abs(s['end'][0] - old_x) < 0.5:
                        s['end'] = (stop_x, s['end'][1])
                    if abs(s['start'][0] - old_x) < 0.5:
                        s['start'] = (stop_x, s['start'][1])
                self.get_logger().info(
                    f'Detected East end wall at x={obs_xmin:.2f}; snapped lane turn x={stop_x:.2f}'
                )
            return pose[0] >= (seg['end'][0] - self.wp_tol)

        stop_x = obs_xmax + self.end_turn_margin
        old_x = seg['end'][0]
        if stop_x > old_x + 0.05:
            self.corridor_bounds = (obs_xmax, x_max, y_south, y_north)
            for s in self.segments[self.seg_idx:]:
                if abs(s['end'][0] - old_x) < 0.5:
                    s['end'] = (stop_x, s['end'][1])
                if abs(s['start'][0] - old_x) < 0.5:
                    s['start'] = (stop_x, s['start'][1])
            self.get_logger().info(
                f'Detected West end wall at x={obs_xmax:.2f}; snapped lane turn x={stop_x:.2f}'
            )
        return pose[0] <= (seg['end'][0] + self.wp_tol)

    def _plan_detour(self, pose, seg, obs_box):
        """Plan a 3-point bypass around the obstacle inside safe corridor bounds."""
        rx, _ry, _ryaw = pose
        obs_xmin, obs_xmax, obs_ymin, obs_ymax, lane_dir_x = obs_box
        y_lane = seg['y_lane']
        y_min_safe, y_max_safe = self.y_lane_bounds
        half_w = self.robot_width * 0.5

        cand_north = obs_ymax + half_w + self.bypass_margin
        cand_south = obs_ymin - half_w - self.bypass_margin
        _, _, y_south, y_north = self.corridor_bounds
        # Prefer leaving comfortable corner-swing + ultrasonic room from outer wall when obstacle permits
        north_turn_cap = max(obs_ymax + half_w + 0.14, y_north - (self.robot_front + 0.13))
        south_turn_cap = min(obs_ymin - half_w - 0.14, y_south + (self.robot_front + 0.13))
        cand_north = min(cand_north, north_turn_cap)
        cand_south = max(cand_south, south_turn_cap)

        detour_y = None
        if cand_north <= y_max_safe and cand_south >= y_min_safe:
            detour_y = cand_north if abs(cand_north - y_lane) <= abs(cand_south - y_lane) else cand_south
        elif cand_north <= y_max_safe:
            detour_y = cand_north
        elif cand_south >= y_min_safe:
            detour_y = cand_south
        else:
            # Clamp to the wider open side if tight
            detour_y = y_max_safe if (y_max_safe - obs_ymax) >= (obs_ymin - y_min_safe) else y_min_safe

        if lane_dir_x > 0.0:
            est_end_x = max(obs_xmax, obs_xmin + 0.55)
            x_pass = min(seg['end'][0], est_end_x + self.robot_front + self.bypass_margin + 0.25)
        else:
            est_end_x = min(obs_xmin, obs_xmax - 0.55)
            x_pass = max(seg['end'][0], est_end_x - self.robot_front - self.bypass_margin - 0.25)

        y_mid = 0.5 * (self.corridor_bounds[2] + self.corridor_bounds[3])
        self.detour_queue = [
            {
                'start': (rx, _ry),
                'pt': (rx, detour_y),
                'kind': 'DETOUR_SIDE',
                'lane_dir_x': lane_dir_x,
                'y_lane': y_lane,
                'reverse': abs(detour_y - y_mid) > abs(_ry - y_mid),
            },
            {
                'start': (rx, detour_y),
                'pt': (x_pass, detour_y),
                'kind': 'DETOUR_PASS',
                'lane_dir_x': lane_dir_x,
                'y_lane': y_lane,
                'reverse': False,
            },
            {
                'start': (x_pass, detour_y),
                'pt': (x_pass, y_lane),
                'kind': 'DETOUR_RETURN',
                'lane_dir_x': lane_dir_x,
                'y_lane': y_lane,
                'reverse': abs(y_lane - y_mid) > abs(detour_y - y_mid),
            },
        ]
        self.get_logger().info(
            f'Obstacle ahead x=[{obs_xmin:.2f},{obs_xmax:.2f}] y=[{obs_ymin:.2f},{obs_ymax:.2f}] '
            f'-> detour via y={detour_y:.2f} to x_pass={x_pass:.2f}, then resume y={y_lane:.2f}'
        )

    def _side_clear_for_lane_return(self, pose, y_lane: float) -> bool:
        """Return False if an interior obstacle still lies beside the robot toward y_lane."""
        scan = self.latest_scan
        if scan is None or self.corridor_bounds is None:
            return True
        rx, ry, ryaw = pose
        x_min, x_max, y_south, y_north = self.corridor_bounds
        y_lo, y_hi = min(ry, y_lane) - 0.10, max(ry, y_lane) + 0.10
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            ang = scan.angle_min + i * scan.angle_increment
            wx = rx + r * math.cos(ryaw + ang)
            wy = ry + r * math.sin(ryaw + ang)
            if not (x_min + 0.35 <= wx <= x_max - 0.35 and y_south + 0.20 <= wy <= y_north - 0.20):
                continue
            if abs(wx - rx) <= (self.robot_front + 0.10) and y_lo <= wy <= y_hi:
                return False
        return True

    def _side_wall_repulsion(self) -> float:
        """Compute angular bias from LiDAR side/corner clearance (zero outside deadband)."""
        scan = self.latest_scan
        if scan is None:
            return 0.0

        half_w = self.robot_width * 0.5
        min_lat = max(0.15, half_w - 0.05)
        left_min, right_min = math.inf, math.inf
        for i, r in enumerate(scan.ranges):
            if not math.isfinite(r) or r < scan.range_min or r > scan.range_max:
                continue
            ang = scan.angle_min + i * scan.angle_increment
            x_loc = r * math.cos(ang)
            y_loc = r * math.sin(ang)
            if not (-self.robot_rear <= x_loc <= self.robot_front + 0.25):
                continue
            if min_lat <= y_loc <= 0.70:
                left_min = min(left_min, y_loc)
            elif -0.70 <= y_loc <= -min_lat:
                right_min = min(right_min, -y_loc)

        target_side = half_w + min(0.055, self.wall_clearance * 0.55)
        bias = 0.0
        if left_min < target_side:
            bias -= self.wall_repel_gain * (target_side - left_min)
        if right_min < target_side:
            bias += self.wall_repel_gain * (target_side - right_min)
        return max(-0.45, min(0.45, bias))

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
            # Maintain a minimum forward lookahead along the segment line so lateral
            # AMCL jitter near segment ends cannot twist the nose toward a side wall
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
            twist.angular.z = max(-self.turn_speed, min(self.turn_speed, 1.4 * yaw_err))
            # When reversing away from an outer zone, back up gently while turning so the
            # longer front nose pulls inward instead of sweeping through the side wall
            if (
                reverse
                and abs(yaw_err) <= 2.1
                and dist_to_end > 0.25
                and abs(ry) > 0.25
                and min(self.us_rear.values()) >= self.us_stop_dist + 0.10
            ):
                twist.linear.x = -0.20
            else:
                twist.linear.x = 0.0
        else:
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
            self._measure_corridor_and_plan(pose)
            return

        self._update_footprint_trace(pose)
        self._tick_counter += 1
        if self._tick_counter % 5 == 0:
            self._publish_metrics_and_grid('RUNNING')
        if self._tick_counter % 50 == 0 and self.seg_idx < len(self.segments):
            cov_pct, ovl_pct, covered, overlapped, cleanable = self._compute_metrics()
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
            self.get_logger().info(
                f'  Coverage: {cov_pct:.2f}% ({covered}/{cleanable} cells)'
            )
            self.get_logger().info(
                f'  Overlap:  {ovl_pct:.2f}% ({overlapped}/{covered} covered cells)'
            )
            return

        seg = self.segments[self.seg_idx]

        # Execute active detour waypoints first, then resume the lane
        if self.detour_queue:
            item = self.detour_queue[0]
            target = item['pt']
            repel = item['kind'] == 'DETOUR_PASS'
            start_pt = item['start']
            rev = bool(item.get('reverse', False))
            det_turn = 0.12 if item['kind'] == 'DETOUR_PASS' else 0.28
            det_tol = min(0.04, self.wp_tol) if item['kind'] == 'DETOUR_SIDE' else self.wp_tol
            det_reached = self._drive_toward(
                pose,
                start_pt,
                target,
                apply_wall_repulsion=repel,
                reverse=rev,
                turn_thresh=det_turn,
                tol=det_tol,
            )
            us_dir_min = min(self.us_rear.values()) if rev else min(self.us_front.values())
            us_side_done = (
                item['kind'] == 'DETOUR_SIDE'
                and us_dir_min < self.us_stop_dist + 0.02
                and abs(pose[1] - target[1]) <= 0.16
                and abs(pose[1] - item['start'][1]) >= 0.20
            )
            if det_reached or us_side_done:
                if us_side_done and len(self.detour_queue) >= 3:
                    for nxt, k in ((self.detour_queue[1], 'start'), (self.detour_queue[1], 'pt'), (self.detour_queue[2], 'start')):
                        nxt[k] = (nxt[k][0], pose[1])
                    self.get_logger().info(
                        f'Bypass shifted to y={pose[1]:.2f} (ultrasonic wall margin); advancing past obstacle'
                    )
                if (
                    item['kind'] == 'DETOUR_PASS'
                    and not self._side_clear_for_lane_return(pose, item['y_lane'])
                ):
                    ext_x = target[0] + item['lane_dir_x'] * 0.35
                    x_lo, x_hi = min(seg['start'][0], seg['end'][0]), max(seg['start'][0], seg['end'][0])
                    ext_x = max(x_lo, min(x_hi, ext_x))
                    if abs(ext_x - target[0]) > 0.05:
                        item['pt'] = (ext_x, target[1])
                        self.detour_queue[-1]['pt'] = (ext_x, item['y_lane'])
                        self.detour_queue[-1]['start'] = (ext_x, target[1])
                        return
                self.cmd_pub.publish(Twist())
                self.detour_queue.pop(0)
                if not self.detour_queue:
                    self.get_logger().info(
                        f'Resuming lane y={seg["y_lane"]:.2f} toward x={seg["end"][0]:.2f}'
                    )
            return

        if seg['kind'] == 'LANE':
            det = self._detect_interior_obstacle_ahead(pose, seg)
            if det is not None:
                if det[0] == 'END_WALL':
                    if self._snap_lane_to_end_wall(pose, seg, det[1], det[2], det[3]):
                        self.cmd_pub.publish(Twist())
                        self.seg_idx += 1
                        return
                else:
                    self.cmd_pub.publish(Twist())
                    self._plan_detour(pose, seg, det[1:])
                    return

        reached = self._drive_toward(
            pose,
            seg['start'],
            seg['end'],
            apply_wall_repulsion=(seg['kind'] == 'LANE'),
            reverse=bool(seg.get('reverse', False)),
            turn_thresh=0.45 if seg['kind'] == 'LANE' else 0.28,
        )
        if reached:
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
