#!/usr/bin/env python3
"""Thin ROS 2 node orchestrating grid coverage planning, reactive avoidance, and control."""

import math
import os
import sys

# Ensure sibling `coverage/` package resolves both via symlinked install and direct execution.
_SCRIPT_DIR = os.path.dirname(os.path.realpath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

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

from coverage.follower import VelocityController
from coverage.grid_planner import GridCoveragePlanner, wrap_angle, yaw_from_quat
from coverage.metrics import FootprintTracker
from coverage.nav2_bridge import Nav2GoalExecutor, compute_nav2_batch
from coverage.obstacle_avoidance import (
    ReactiveAvoidance,
    apply_live_end_wall_pullback,
    collect_sensor_pts,
)


class CoveragePlannerNode(Node):
    """Map-general sensor-driven boustrophedon coverage planner and reactive follower."""

    def __init__(self):
        super().__init__('coverage_planner_node')

        default_cfg = os.path.join(
            get_package_share_directory('hrl_bot'), 'config', 'coverage.yaml'
        )
        self.declare_parameter('coverage_file', default_cfg)
        with open(self.get_parameter('coverage_file').value, 'r', encoding='utf-8') as f:
            cfg = yaml.safe_load(f) or {}

        defaults = {
            'overlap': 0.10,
            'wall_clearance': 0.10,
            'robot_width': 0.62,
            'robot_front': 0.45,
            'robot_rear': 0.15,
            'end_turn_margin': 0.66,
            'cruise_speed': 0.35,
            'turn_speed': 0.65,
            'lookahead_dist': 0.70,
            'waypoint_tolerance': 0.14,
            'obs_detect_dist': 0.85,
            'obs_cone_half_rad': 0.35,
            'us_stop_dist': 0.14,
            'bypass_margin': 0.28,
            'wall_repel_gain': 3.0,
            'revisit_travel_m': 0.75,
            'obs_wait_sec': 1.2,
            'home_yaw_tolerance': 0.12,
            'nav2_wait_timeout_sec': 5.0,
            'nav2_stall_timeout_sec': 25.0,
            'nav2_goal_timeout_sec': 120.0,
            'nav2_max_retries': 1.0,
        }
        for key, fallback in defaults.items():
            self.declare_parameter(key, float(cfg.get(key, fallback)))
        self.declare_parameter('depth_topic', '/camera/points_filtered')
        self.declare_parameter('cmd_vel_topic', str(cfg.get('cmd_vel_topic', '/cmd_vel_cov')))
        self.declare_parameter('return_home', bool(cfg.get('return_home', True)))
        self.declare_parameter(
            'use_nav2_transit_return', bool(cfg.get('use_nav2_transit_return', True))
        )
        self.declare_parameter(
            'nav2_fallback_to_custom', bool(cfg.get('nav2_fallback_to_custom', True))
        )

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
        self.return_home = bool(self.get_parameter('return_home').value)
        self.home_yaw_tol = float(self.get_parameter('home_yaw_tolerance').value)
        self.use_nav2_transit_return = bool(self.get_parameter('use_nav2_transit_return').value)
        self.nav2_fallback_to_custom = bool(self.get_parameter('nav2_fallback_to_custom').value)

        self.nav2 = (
            Nav2GoalExecutor(
                node=self,
                wait_timeout_sec=float(self.get_parameter('nav2_wait_timeout_sec').value),
                stall_timeout_sec=float(self.get_parameter('nav2_stall_timeout_sec').value),
                goal_timeout_sec=float(self.get_parameter('nav2_goal_timeout_sec').value),
                max_retries=int(self.get_parameter('nav2_max_retries').value),
            )
            if self.use_nav2_transit_return
            else None
        )

        self.planner = GridCoveragePlanner(
            robot_width=self.robot_width,
            robot_front=self.robot_front,
            overlap=self.overlap,
            wall_clearance=self.wall_clearance,
            end_turn_margin=self.end_turn_margin,
        )
        self.avoidance = ReactiveAvoidance(
            robot_width=self.robot_width,
            robot_front=self.robot_front,
            robot_rear=self.robot_rear,
            wall_clearance=self.wall_clearance,
            obs_detect_dist=self.obs_detect_dist,
            bypass_margin=self.bypass_margin,
            wall_repel_gain=self.wall_repel_gain,
        )
        self.follower = VelocityController(
            cruise_speed=self.cruise_speed,
            turn_speed=self.turn_speed,
            lookahead_dist=self.lookahead_dist,
            wp_tol=self.wp_tol,
            us_stop_dist=self.us_stop_dist,
        )

        # Sensor & localization state
        self.latest_scan = None
        self.latest_depth_pts = None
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

        # Runtime planning & execution state
        self.grid_map = None
        self.tracker = None
        self.home_pose = None
        self.planned = False
        self.returning_home = False
        self._aligning_home_yaw = False
        self._align_ticks = 0
        self._final_cov_metrics = None
        self.finished = False
        self.segments = []
        self.seg_idx = 0
        self.detour_queue = []
        self._tick_counter = 0
        self._obs_pause_start = None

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
        for sensor_key in ('front_left', 'front_right', 'rear_left', 'rear_right'):
            self.create_subscription(
                Range, f'/us/{sensor_key}/range', lambda msg, k=sensor_key: self._on_us(k, msg), 10
            )

        cmd_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)
        self.path_pub = self.create_publisher(Path, '/coverage/plan', 10)
        self.grid_pub = self.create_publisher(OccupancyGrid, '/coverage_grid', 10)
        self.metrics_pub = self.create_publisher(String, '/coverage/metrics', 10)

        self.timer = self.create_timer(0.1, self._control_tick)
        self.get_logger().info('Dynamic coverage planner waiting for /map, /scan, and localization...')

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
        # Reject non-finite returns and depth_points_node's 3.4m synthetic horizon-clearing ring.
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
            tf = self.tf_buffer.lookup_transform('map', 'base_footprint', rclpy.time.Time())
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
                tf = self.tf_buffer.lookup_transform('base_footprint', fid, rclpy.time.Time())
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

    def _scan_offset(self):
        return self._get_sensor_offset(getattr(getattr(self.latest_scan, 'header', None), 'frame_id', ''))

    def _collect_pts(self, pose):
        depth_fresh = (
            self.latest_depth_pts is not None
            and (self._now_sec() - self.latest_depth_time) <= 0.6
        )
        return collect_sensor_pts(
            pose=pose,
            scan=self.latest_scan,
            scan_offset=self._scan_offset(),
            depth_pts=self.latest_depth_pts if depth_fresh else None,
            depth_offset=self._get_sensor_offset(self.latest_depth_frame),
        )

    def _publish_twist(self, vx: float, wz: float):
        twist = Twist()
        twist.linear.x = float(vx)
        twist.angular.z = float(wz)
        self.cmd_pub.publish(twist)

    def _measure_and_plan(self, pose) -> bool:
        m = self.map_msg
        res = float(m.info.resolution)
        ox, oy = float(m.info.origin.position.x), float(m.info.origin.position.y)
        mw, mh = int(m.info.width), int(m.info.height)
        occ_arr = np.array(m.data, dtype=np.int16).reshape((mh, mw))

        grid_map, segments, stats = self.planner.plan(occ_arr, res, ox, oy, pose)
        if stats.get('error') == 'empty_cleanable':
            self.get_logger().warn('Empty reachable cleanable area on /map', throttle_duration_sec=3.0)
            return False
        if stats.get('error') == 'no_cells':
            self.get_logger().warn('BCD produced zero coverable cells', throttle_duration_sec=3.0)
            return False

        self.grid_map = grid_map
        self.segments = segments
        self.home_pose = (float(pose[0]), float(pose[1]), float(pose[2]))
        self.avoidance.reset_grid(grid_map.shape)
        self.tracker = FootprintTracker(
            grid_origin=grid_map.origin,
            grid_res=grid_map.res,
            grid_shape=grid_map.shape,
            cleanable_mask=grid_map.cleanable_mask,
            robot_width=self.robot_width,
            robot_front=self.robot_front,
            robot_rear=self.robot_rear,
            revisit_travel_m=self.revisit_travel_m,
        )

        self._publish_plan_path()
        n_lanes = sum(1 for s in self.segments if s['kind'] == 'LANE')
        clean_n = stats['cleanable_count']
        mode_tag = 'hybrid(nav2=TRANSIT/RETURN, custom=LANE)' if self.use_nav2_transit_return else 'custom(all)'
        self.get_logger().info(
            f'Planned dynamic BCD coverage [{mode_tag}]: cells={stats["n_cells"]}/{stats["n_raw_cells"]} | '
            f'segments={len(self.segments)} (lanes={n_lanes}) | '
            f'cleanable={clean_n} cells ({clean_n * res * res:.1f} m^2)'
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

    def _compute_metrics(self):
        if self._final_cov_metrics is not None:
            return self._final_cov_metrics
        if self.tracker is None:
            return 0.0, 0.0, 0, 0, 0
        return self.tracker.compute_metrics()

    def _publish_metrics_and_grid(self, state: str):
        cov_pct, ovl_pct, covered, overlapped, cleanable = self._compute_metrics()
        msg = String()
        msg.data = (
            f'state={state} seg={self.seg_idx}/{len(self.segments)} '
            f'coverage={cov_pct:.2f}% ({covered}/{cleanable}) '
            f'overlap={ovl_pct:.2f}% ({overlapped}/{covered})'
        )
        self.metrics_pub.publish(msg)

        mh, mw = self.grid_map.shape
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info.resolution = self.grid_map.res
        grid.info.width = mw
        grid.info.height = mh
        grid.info.origin.position.x = self.grid_map.origin[0]
        grid.info.origin.position.y = self.grid_map.origin[1]
        grid.info.origin.orientation.w = 1.0
        grid.data = self.tracker.build_grid_data().ravel().tolist()
        self.grid_pub.publish(grid)

    def _replan_around_obstacle(self, pose, seg, obs_world_pts, front_along: float, pts):
        queue, new_seg_idx, level, msg = self.avoidance.replan_around_obstacle(
            pose=pose,
            seg=seg,
            segments=self.segments,
            seg_idx=self.seg_idx,
            obs_world_pts=obs_world_pts,
            front_along=front_along,
            pts=pts,
            grid_map=self.grid_map,
            planner=self.planner,
            now=self._now_sec(),
        )
        self.detour_queue = queue
        self.seg_idx = new_seg_idx
        if level == 'INFO':
            self.get_logger().info(msg)
        else:
            self.get_logger().warn(msg)

    def _step_detour(self, pose, seg):
        item = self.detour_queue[0]
        target = item['pt']
        repel = item['kind'] == 'DETOUR_PASS'
        rev = bool(item.get('reverse', False))
        if not rev:
            pts = self._collect_pts(pose)
            det_sub = self.avoidance.detect_ahead(
                pose,
                {'start': item['start'], 'end': target, 'kind': item['kind']},
                pts,
                self.grid_map,
                ignore_temp_occ=True,
            )
            if det_sub is not None and det_sub[0] == 'OBSTACLE':
                sx, sy = seg['start']
                tx, ty = seg['end']
                slen = max(1e-3, math.hypot(tx - sx, ty - sy))
                ux, uy = (tx - sx) / slen, (ty - sy) / slen
                fa = min((wx - pose[0]) * ux + (wy - pose[1]) * uy for wx, wy in det_sub[1])
                self.follower.reset_turn()
                self.cmd_pub.publish(Twist())
                self._replan_around_obstacle(pose, seg, det_sub[1], max(0.0, fa), pts)
                return

        det_turn = 0.20 if item['kind'] == 'DETOUR_PASS' else 0.28
        det_reached, vx, wz = self.follower.compute_cmd(
            pose=pose,
            start_pt=item['start'],
            target_pt=target,
            apply_wall_repulsion=repel,
            reverse=rev,
            turn_thresh=det_turn,
            tol=None,
            scan=self.latest_scan,
            scan_offset=self._scan_offset(),
            us_front=self.us_front,
            us_rear=self.us_rear,
            wall_dist_fn=self.grid_map.wall_dist_at,
            avoidance=self.avoidance,
        )
        if not det_reached:
            self._publish_twist(vx, wz)
            return

        self.follower.reset_turn()
        self.cmd_pub.publish(Twist())
        self.detour_queue.pop(0)
        if not self.detour_queue:
            self.get_logger().info(
                f'Resuming seg {self.seg_idx + 1}/{len(self.segments)} ({seg["kind"]})'
            )

    def _step_segment(self, pose, seg):
        if (
            seg['kind'] in ('LANE', 'TRANSIT', 'RETURN')
            and math.hypot(seg['end'][0] - pose[0], seg['end'][1] - pose[1]) > self.wp_tol
        ):
            pts = self._collect_pts(pose)
            det = self.avoidance.detect_ahead(pose, seg, pts, self.grid_map)
            if det is not None:
                self.cmd_pub.publish(Twist())
                if det[0] == 'END_WALL':
                    self._obs_pause_start = None
                    apply_live_end_wall_pullback(
                        pose=pose,
                        seg=seg,
                        segments=self.segments,
                        seg_idx=self.seg_idx,
                        wall_dist_ahead=det[1],
                        robot_front=self.robot_front,
                        end_turn_margin=self.end_turn_margin,
                    )
                    cov_pct, _, covered, _, cleanable = self._compute_metrics()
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
                self._replan_around_obstacle(pose, seg, det[1], det[2], pts)
                return
            self._obs_pause_start = None

        rev_seg = bool(seg.get('reverse', False))
        reached, vx, wz = self.follower.compute_cmd(
            pose=pose,
            start_pt=seg['start'],
            target_pt=seg['end'],
            apply_wall_repulsion=(seg['kind'] in ('LANE', 'TRANSIT', 'RETURN')),
            reverse=rev_seg,
            turn_thresh=0.45 if seg['kind'] == 'LANE' else 0.28,
            tol=None,
            scan=self.latest_scan,
            scan_offset=self._scan_offset(),
            us_front=self.us_front,
            us_rear=self.us_rear,
            wall_dist_fn=self.grid_map.wall_dist_at,
            avoidance=self.avoidance,
        )
        if not reached and self.follower.check_us_early_reach(pose, seg, self.us_front, self.us_rear):
            reached = True
        if reached:
            self.follower.reset_turn()
            self.cmd_pub.publish(Twist())
            cov_pct, ovl_pct, covered, _, cleanable = self._compute_metrics()
            self.get_logger().info(
                f'Finished {seg["kind"]} {self.seg_idx + 1}/{len(self.segments)} '
                f'| coverage={cov_pct:.1f}% ({covered}/{cleanable}) | overlap={ovl_pct:.1f}%'
            )
            self.seg_idx += 1
        else:
            self._publish_twist(vx, wz)

    def _complete_mission(self, state: str = 'COMPLETED'):
        self.cmd_pub.publish(Twist())
        self.finished = True
        self._publish_metrics_and_grid(state)

    def _start_return_home(self, pose):
        self.follower.reset_turn()
        self.cmd_pub.publish(Twist())
        self._final_cov_metrics = self.tracker.compute_metrics()
        cov_pct, ovl_pct, covered, overlapped, cleanable = self._final_cov_metrics
        self.get_logger().info('=== Corridor Coverage COMPLETED ===')
        self.get_logger().info(f'  Coverage: {cov_pct:.2f}% ({covered}/{cleanable} cells)')
        self.get_logger().info(f'  Overlap:  {ovl_pct:.2f}% ({overlapped}/{covered} covered cells)')

        if not self.return_home or self.home_pose is None:
            self._complete_mission('COMPLETED')
            return

        hx, hy, _ = self.home_pose
        ret_segs = self.planner.plan_return_path(
            self.grid_map,
            (pose[0], pose[1]),
            (hx, hy),
            temp_occ=self.avoidance.temp_occ,
            wp_tol=self.wp_tol,
        )
        self.returning_home = True
        if ret_segs:
            self.segments.extend(ret_segs)
            self._publish_plan_path()
            self._publish_metrics_and_grid('RETURNING_HOME')
            self.get_logger().info(
                f'Returning to start/home ({hx:.2f}, {hy:.2f}) via {len(ret_segs)} RETURN segments'
            )
            return

        self._handle_home_arrival(pose)

    def _handle_home_arrival(self, pose):
        if self.home_pose is not None:
            yaw_err = wrap_angle(self.home_pose[2] - pose[2])
            safe_spin = self.grid_map.wall_dist_at(pose[0], pose[1]) >= (self.robot_front + 0.03)
            if safe_spin and abs(yaw_err) > self.home_yaw_tol and self._align_ticks < 80:
                self._aligning_home_yaw = True
                self._align_ticks += 1
                wz = self.follower.turn_angular_vel(
                    yaw_err, self.latest_scan, self._scan_offset(), self.avoidance
                )
                self._publish_twist(0.0, wz)
                return

        self._aligning_home_yaw = False
        self.follower.reset_turn()
        self._complete_mission('COMPLETED')
        self.get_logger().info(
            f'=== Returned to Start/Home ({pose[0]:.2f}, {pose[1]:.2f}, yaw={pose[2]:.2f} rad) ==='
        )

    def _step_nav2(self, pose):
        start_idx = self.nav2.start_idx
        end_idx = self.nav2.end_idx
        goal_pose = self.nav2.goal_pose
        kind = self.nav2.kind
        cell_id = self.nav2.cell_id

        status, detail = self.nav2.step(self._now_sec(), pose)
        if status == 'WAITING':
            if detail == 'WAIT_SERVER':
                self.get_logger().info(
                    'Waiting for Nav2 navigate_to_pose action server...', throttle_duration_sec=2.0
                )
            elif detail == 'RETRY_CLEAR':
                self.get_logger().warn(
                    f'Nav2 {kind} interrupted; clearing costmaps and retrying'
                )
            return

        self.follower.reset_turn()
        self.cmd_pub.publish(Twist())

        if status == 'SUCCEEDED':
            cov_pct, ovl_pct, covered, _, cleanable = self._compute_metrics()
            self.get_logger().info(
                f'{detail} | seg={end_idx + 1}/{len(self.segments)} '
                f'| coverage={cov_pct:.1f}% ({covered}/{cleanable}) | overlap={ovl_pct:.1f}%'
            )
            self.seg_idx = end_idx + 1
            if self.returning_home and self.seg_idx >= len(self.segments):
                self._handle_home_arrival(pose)
            return

        gx, gy, _ = goal_pose
        if not self.nav2_fallback_to_custom:
            self.get_logger().warn(f'Nav2 {kind} failed ({detail}); skipping batch')
            self.seg_idx = end_idx + 1
            return

        self.get_logger().warn(
            f'Nav2 {kind} failed ({detail}); falling back to custom controller toward ({gx:.2f}, {gy:.2f})'
        )
        replanned = self.planner.plan_connector_segments(
            grid_map=self.grid_map,
            current_xy=(pose[0], pose[1]),
            goal_xy=(gx, gy),
            kind=kind,
            cell_id=cell_id,
            temp_occ=self.avoidance.temp_occ,
            wp_tol=self.wp_tol,
        )
        if replanned:
            for item in replanned:
                item['force_custom'] = True
            self.segments = self.segments[:start_idx] + replanned + self.segments[end_idx + 1 :]
            self.seg_idx = start_idx
            self._publish_plan_path()
        elif math.hypot(gx - pose[0], gy - pose[1]) <= max(self.wp_tol, 0.25):
            self.seg_idx = end_idx + 1
        else:
            for idx in range(start_idx, min(end_idx + 1, len(self.segments))):
                self.segments[idx]['force_custom'] = True
            self.seg_idx = start_idx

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

        if not self.returning_home:
            self.tracker.update(pose)
        self._tick_counter += 1
        state = 'RETURNING_HOME' if self.returning_home else 'RUNNING'
        if self._tick_counter % 5 == 0:
            self._publish_metrics_and_grid(state)
        if self._tick_counter % 50 == 0 and self.seg_idx < len(self.segments):
            via = ' (Nav2)' if (self.nav2 is not None and self.nav2.active) else ''
            if self.returning_home and self.home_pose is not None:
                d_home = math.hypot(self.home_pose[0] - pose[0], self.home_pose[1] - pose[1])
                self.get_logger().info(
                    f'Returning home{via}: seg={self.seg_idx + 1}/{len(self.segments)} '
                    f'| pos=({pose[0]:.2f}, {pose[1]:.2f}) | dist={d_home:.2f}m'
                )
            else:
                cov_pct, ovl_pct, covered, _, cleanable = self._compute_metrics()
                self.get_logger().info(
                    f'Progress{via}: seg={self.seg_idx + 1}/{len(self.segments)} '
                    f'({self.segments[self.seg_idx]["kind"]}) | '
                    f'pos=({pose[0]:.2f}, {pose[1]:.2f}) | '
                    f'cov={cov_pct:.1f}% ({covered}/{cleanable}) | ovl={ovl_pct:.1f}%'
                )

        if self._aligning_home_yaw:
            self._handle_home_arrival(pose)
            return

        if self.nav2 is not None and self.nav2.active:
            self._step_nav2(pose)
            return

        if self.seg_idx >= len(self.segments):
            if not self.returning_home:
                self._start_return_home(pose)
            else:
                self._handle_home_arrival(pose)
            return

        seg = self.segments[self.seg_idx]
        if self.detour_queue:
            self._step_detour(pose, seg)
            return

        if (
            self.use_nav2_transit_return
            and self.nav2 is not None
            and seg['kind'] in ('TRANSIT', 'RETURN')
            and not seg.get('force_custom', False)
        ):
            end_idx, goal_pose, kind = compute_nav2_batch(self.segments, self.seg_idx, self.home_pose)
            self.follower.reset_turn()
            self.cmd_pub.publish(Twist())
            self.get_logger().info(
                f'Dispatching {kind} segs {self.seg_idx + 1}-{end_idx + 1}/{len(self.segments)} '
                f'to Nav2 -> ({goal_pose[0]:.2f}, {goal_pose[1]:.2f}, yaw={goal_pose[2]:.2f})'
            )
            self.nav2.start_batch(
                start_idx=self.seg_idx,
                end_idx=end_idx,
                goal_pose=goal_pose,
                kind=kind,
                cell_id=int(seg.get('cell_id', 0)),
                now=self._now_sec(),
            )
            self._step_nav2(pose)
            return

        self._step_segment(pose, seg)


def main():
    rclpy.init()
    node = CoveragePlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    if node.nav2 is not None:
        node.nav2.cancel_active()
    node.cmd_pub.publish(Twist())
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
