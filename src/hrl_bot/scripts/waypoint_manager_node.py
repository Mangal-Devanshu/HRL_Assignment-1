#!/usr/bin/env python3

import ament_index_python
import math
import os
from dataclasses import dataclass

import yaml
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav2_msgs.action import NavigateToPose
from std_msgs.msg import String
from std_srvs.srv import Trigger

from hrl_bot.srv import AddWaypoint, CancelWaypoint, ReorderWaypoints

@dataclass
class WaypointItem:
    name: str
    x: float
    y: float
    yaw: float
    attempts: int = 0

class WaypointManagerNode(Node):
    
    def __init__(self):
        super().__init__('waypoint_manager_node')

        default_yaml = os.path.join(
            get_package_share_directory('hrl_bot'), 'config', 'waypoints.yaml'
        )

        self.declare_parameter('waypoints_file',default_yaml)
        cfg = self._load_yaml(self.get_parameter('waypoints_file').value)

        self.declare_parameter('auto_start',bool(cfg.get('auto_start',True)))
        self.declare_parameter('return_to_start',bool(cfg.get('return_to_start',True)))
        self.declare_parameter('blocked_policy',str(cfg.get('blocked_policy','retry')))
        self.declare_parameter('max_retries',int(cfg.get('max_retries',2)))
        self.declare_parameter('retry_delay_sec', float(cfg.get('retry_delay_sec',2.0)))
        self.declare_parameter('stall_timeout_sec',float(cfg.get('stall_timeout_sec',35.0)))
        self.declare_parameter('retry_exhausted_action',str(cfg.get('retry_exhausted_action','skip')))
        self.declare_parameter('min_progress_m', float(cfg.get('min_progress_m', 0.05)))
        self.declare_parameter('detour_motion_m', float(cfg.get('detour_motion_m', 0.35)))
        self.declare_parameter('detour_max_slack_m', float(cfg.get('detour_max_slack_m', 2.5)))
        self.declare_parameter('goal_near_dist_m', float(cfg.get('goal_near_dist_m', 0.30)))
        self.declare_parameter('min_yaw_progress_rad', float(cfg.get('min_yaw_progress_rad', 0.10)))
        self.declare_parameter('max_waypoint_time_sec', float(cfg.get('max_waypoint_time_sec', 120.0)))
    
        self.start_cfg = cfg.get('start_pose', {'name': 'Home', 'x': 0.0, 'y': 0.0, 'yaw':0.0})
        self.pending = []
        self.active = None
        self.outcomes = []

        self.mission_running = bool(self.get_parameter('auto_start').value)
        self.mission_finished = False
        self.amcl_ready = False
        self.summary_logged = False

        self._goal_in_flight = False
        self._active_goal_handle = None
        self._cancel_intent = None # None | 'USER_CANCEL' | 'REORDER' | 'TIMEOUT'
        self._retry_after_sec = 0.0

        self._best_dist = None
        self._anchor_xy = None
        self._anchor_yaw = None
        self._goal_start_sec = 0.0
        self._last_progress_sec = 0.0

        self._load_initial_queue(cfg)

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.amcl_sub = self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._on_amcl, 10)
        self.status_pub = self.create_publisher(String, '/waypoints/status', 10)

        self.add_srv = self.create_service(AddWaypoint, '/waypoints/add', self._on_add)
        self.cancel_srv = self.create_service(CancelWaypoint, '/waypoints/cancel', self._on_cancel)
        self.reorder_srv = self.create_service(ReorderWaypoints,'/waypoints/reorder', self._on_reorder)
        self.start_srv = self.create_service(Trigger, '/waypoints/start', self._on_start)
        self.abort_srv = self.create_service(Trigger, '/waypoints/abort', self._on_abort)
        
        self.timer = self.create_timer(0.2, self._tick)
        self.get_logger().info(f'Loaded queue: {self._queue_names()}')
    

    def _load_yaml(self, path: str) -> dict:
        with open(path, 'r', encoding = 'utf-8') as f:
            return yaml.safe_load(f) or {}

    def _load_initial_queue(self, cfg: dict):
        self.pending = [
            WaypointItem(
                name = str(w['name']),
                x = float(w['x']),
                y = float(w['y']),
                yaw = float(w.get('yaw', 0.0))
            )
            for w in cfg.get('waypoints', [])
        ]
        if self.get_parameter('return_to_start').value:
            home_name = str(self.start_cfg.get('name','Home'))
            if not self.pending or self.pending[-1].name != home_name:
                self.pending.append(
                    WaypointItem(
                        name = home_name,
                        x = float(self.start_cfg.get('x', 0.0)),
                        y = float(self.start_cfg.get('y', 0.0)),
                        yaw = float(self.start_cfg.get('yaw', 0.0))
                    )
                )
    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9
    
    def _queue_names(self):
        names = [self.active.name] if self.active else []
        names.extend(w.name for w in self.pending)
        return names
    
    def _publish_status(self, state: str):
        msg = String()
        msg.data = (
            f'state = {state} active = {self.active.name if self.active else "none"}'
            f'pending = {[w.name for w in self.pending]} outcomes = {self.outcomes}'
        )
        self.status_pub.publish(msg)

    def _on_amcl(self, _msg):
        self.amcl_ready = True
    
    @staticmethod
    def _yaw_from_quat(q) -> float:
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny_cosp, cosy_cosp)

    def _on_feedback(self, feedback_msg):
        if self.active is None:
            return
        fb = feedback_msg.feedback
        pos = fb.current_pose.pose.position
        yaw = self._yaw_from_quat(fb.current_pose.pose.orientation)
        raw_dist = float(fb.distance_remaining)
        goal_xy_dist = math.hypot(self.active.x - pos.x, self.active.y - pos.y)

        near_m = float(self.get_parameter('goal_near_dist_m').value)
        dist = (
            raw_dist
            if (math.isfinite(raw_dist) and (raw_dist > 0.01 or goal_xy_dist <= near_m))
            else goal_xy_dist
        )
        now = self._now_sec()

        if self._anchor_xy is None:
            self._anchor_xy = (pos.x, pos.y)
            self._anchor_yaw = yaw

        progressed = False
        min_prog = float(self.get_parameter('min_progress_m').value)
        if self._best_dist is None or dist < (self._best_dist - min_prog):
            self._best_dist = dist
            self._anchor_xy = (pos.x, pos.y)
            self._anchor_yaw = yaw
            progressed = True

        # Allow obstacle detours without triggering false stalls while bounding drift
        detour_m = float(self.get_parameter('detour_motion_m').value)
        slack_m = float(self.get_parameter('detour_max_slack_m').value)
        moved = math.hypot(pos.x - self._anchor_xy[0], pos.y - self._anchor_xy[1])
        if (
            not progressed
            and moved >= detour_m
            and dist <= (self._best_dist + slack_m)
        ):
            self._anchor_xy = (pos.x, pos.y)
            self._anchor_yaw = yaw
            progressed = True

        # Allow in-place final yaw alignment once within goal XY neighborhood
        min_yaw = float(self.get_parameter('min_yaw_progress_rad').value)
        dyaw = abs(math.atan2(math.sin(yaw - self._anchor_yaw), math.cos(yaw - self._anchor_yaw)))
        if not progressed and goal_xy_dist <= near_m and dyaw >= min_yaw:
            self._anchor_yaw = yaw
            progressed = True

        if progressed:
            self._last_progress_sec = now

    def _tick(self):
        if not self.mission_running or self.mission_finished:
            return
        
        if not self.amcl_ready or not self.nav_client.server_is_ready():
            self.get_logger().info('Waiting for /amcl_pose or navigate_to_pose...', throttle_duration_sec=5.0)
            return
        
        now = self._now_sec()
        if now < self._retry_after_sec:
            return 

        if self._goal_in_flight:
            stall_limit = float(self.get_parameter('stall_timeout_sec').value)
            max_wp_limit = float(self.get_parameter('max_waypoint_time_sec').value)
            stalled = stall_limit > 0.0 and (now - self._last_progress_sec) > stall_limit
            timed_out = max_wp_limit > 0.0 and (now - self._goal_start_sec) > max_wp_limit
            if (
                self._active_goal_handle is not None
                and self._cancel_intent is None
                and (stalled or timed_out)
            ):
                why = f'stalled for {stall_limit:.1f}s' if stalled else f'exceeded {max_wp_limit:.1f}s limit'
                self.get_logger().warn(
                    f'Waypoint "{self.active.name}" {why}; canceling to apply blocked policy'
                )
                self._cancel_intent = 'TIMEOUT'
                self._active_goal_handle.cancel_goal_async()
            return

        if not self.pending:
            self.mission_finished = True
            self.mission_running = False
            if not self.summary_logged:
                self.summary_logged = True
                self._log_summary('COMPLETED')
            return

        self.active = self.pending.pop(0)
        self._send_active_goal()

    def _send_active_goal(self):
        wp = self.active
        wp.attempts += 1
        self._goal_in_flight = True
        self._active_goal_handle = None
        self._cancel_intent = None
        self._best_dist = None
        self._anchor_xy = None
        self._anchor_yaw = None
        now = self._now_sec()
        self._goal_start_sec = now
        self._last_progress_sec = now

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = wp.x
        goal.pose.pose.position.y = wp.y
        goal.pose.pose.orientation.z = math.sin(wp.yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(wp.yaw / 2.0)

        self.get_logger().info(
            f'Navigating to "{wp.name}" ({wp.x:.2f}, {wp.y:.2f}, yaw={wp.yaw:.2f}) '
            f'[attempt {wp.attempts}]'
        )
        self._publish_status('NAVIGATING')

        send_future = self.nav_client.send_goal_async(
            goal, feedback_callback=self._on_feedback
        )
        send_future.add_done_callback(self._on_goal_response)

    def _on_goal_response(self, future):
        goal_handle = future.result()
        if not goal_handle.accepted:
            self.get_logger().warn(f'Goal "{self.active.name}" rejected by Nav2')
            self._handle_failure('REJECTED')
            return

        self._active_goal_handle = goal_handle
        # Handle cancellation queued before goal was accepted
        if self._cancel_intent is not None:
            goal_handle.cancel_goal_async()

        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._on_result)

    def _on_result(self, future):
        result = future.result()
        status = result.status
        intent = self._cancel_intent
        wp = self.active

        self._goal_in_flight = False
        self._active_goal_handle = None
        self._cancel_intent = None

        if wp is None:
            return

        if status == GoalStatus.STATUS_SUCCEEDED:
            self.get_logger().info(f'Reached "{wp.name}" in {wp.attempts} attempt(s)')
            self.outcomes.append((wp.name, 'REACHED', wp.attempts))
            if intent == 'REORDER':
                self.pending = [w for w in self.pending if w.name != wp.name]
            self.active = None
            self._publish_status('WAYPOINT_REACHED')
            return

        if intent == 'REORDER':
            self.get_logger().info(f'Preempted "{wp.name}" due to queue reorder')
            self.active = None
            self._publish_status('REORDERED')
            return

        if intent == 'USER_CANCEL':
            self.get_logger().info(f'Canceled active waypoint "{wp.name}"')
            self.outcomes.append((wp.name, 'CANCELED', wp.attempts))
            self.active = None
            self._publish_status('CANCELED')
            return

        reason = 'TIMEOUT' if intent == 'TIMEOUT' else f'STATUS_{status}'
        self._handle_failure(reason)

    def _handle_failure(self, reason: str):
        wp = self.active
        self._goal_in_flight = False
        self._active_goal_handle = None
        self._cancel_intent = None

        policy = str(self.get_parameter('blocked_policy').value).lower()
        max_retries = int(self.get_parameter('max_retries').value)
        retry_delay = float(self.get_parameter('retry_delay_sec').value)
        exhausted_action = str(
            self.get_parameter('retry_exhausted_action').value
        ).lower()

        self.get_logger().warn(
            f'Waypoint "{wp.name}" failed ({reason}) on attempt {wp.attempts}; '
            f'policy={policy}'
        )

        if policy == 'retry' and wp.attempts <= max_retries:
            self.pending.insert(0, wp)
            self.active = None
            self._retry_after_sec = self._now_sec() + retry_delay
            self._publish_status('RETRY_WAIT')
            return

        action = exhausted_action if policy == 'retry' else policy
        if action == 'abort':
            self.outcomes.append((wp.name, f'ABORTED ({reason})', wp.attempts))
            self.active = None
            for rem in self.pending:
                self.outcomes.append((rem.name, 'NOT_ATTEMPTED', rem.attempts))
            self.pending.clear()
            self.mission_running = False
            self.mission_finished = True
            self.summary_logged = True
            self._log_summary('ABORTED')
            return

        # Default fallback: skip unreachable waypoint and continue
        self.outcomes.append((wp.name, f'SKIPPED ({reason})', wp.attempts))
        self.active = None
        self._publish_status('SKIPPED')

    def _log_summary(self, final_state: str):
        self.get_logger().info(f'=== Mission {final_state} ===')
        for name, outcomes, attempts in self.outcomes:
            self.get_logger().info(
                f'  - {name}: {outcomes} (attempts={attempts})'
            )
        self._publish_status(final_state)

    # ---------- Runtime Services ----------

    def _on_add(self, req: AddWaypoint.Request, res: AddWaypoint.Response):
        name = req.name.strip()
        if not name:
            res.success, res.message, res.queue = (
                False,
                'Waypoint name must not be empty',
                self._queue_names(),
            )
            return res

        if name in self._queue_names():
            res.success, res.message, res.queue = (
                False,
                f'Waypoint "{name}" already in queue',
                self._queue_names(),
            )
            return res

        item = WaypointItem(
            name=name, x=float(req.x), y=float(req.y), yaw=float(req.yaw)
        )
        if req.index < 0 or req.index >= (len(self.pending) + (1 if self.active else 0)):
            self.pending.append(item)
        elif req.index == 0 and self.active is not None:
            # Preempt active waypoint and put old active immediately behind new item
            self.pending.insert(0, self.active)
            self.pending.insert(0, item)
            if self._active_goal_handle is not None and self._cancel_intent is None:
                self._cancel_intent = 'REORDER'
                self._active_goal_handle.cancel_goal_async()
        else:
            offset = 1 if self.active is not None else 0
            self.pending.insert(max(0, req.index - offset), item)

        self.mission_finished = False
        self.summary_logged = False
        res.success = True
        res.message = f'Added "{name}"'
        res.queue = self._queue_names()
        self.get_logger().info(f'Runtime add -> {res.queue}')
        return res

    def _on_cancel(self, req: CancelWaypoint.Request, res: CancelWaypoint.Response):
        target = req.name.strip()
        if self.active and (target == '' or target == self.active.name):
            if self._active_goal_handle is not None and self._cancel_intent is None:
                self._cancel_intent = 'USER_CANCEL'
                self._active_goal_handle.cancel_goal_async()
            elif not self._goal_in_flight:
                self.outcomes.append((self.active.name, 'CANCELED', self.active.attempts))
                self.active = None
            res.success = True
            res.message = f'Canceling active waypoint "{target or self.active.name}"'
            res.queue = self._queue_names()
            return res

        for i, wp in enumerate(self.pending):
            if wp.name == target:
                self.pending.pop(i)
                self.outcomes.append((wp.name, 'CANCELED', wp.attempts))
                res.success = True
                res.message = f'Removed pending waypoint "{target}"'
                res.queue = self._queue_names()
                self.get_logger().info(f'Runtime cancel -> {res.queue}')
                return res

        res.success = False
        res.message = f'Waypoint "{target}" not found in queue'
        res.queue = self._queue_names()
        return res

    def _on_reorder(
        self, req: ReorderWaypoints.Request, res: ReorderWaypoints.Response
    ):
        all_items = ([self.active] if self.active else []) + self.pending
        requested = [n.strip() for n in req.ordered_names]

        if len(requested) != len(all_items) or sorted(requested) != sorted(
            w.name for w in all_items
        ):
            res.success = False
            res.message = (
                f'ordered_names must be a permutation of {self._queue_names()}'
            )
            res.queue = self._queue_names()
            return res

        by_name = {w.name: w for w in all_items}
        reordered = [by_name[n] for n in requested]

        if self.active is None:
            self.pending = reordered
        elif reordered[0].name == self.active.name:
            self.pending = reordered[1:]
        else:
            # New head waypoint replaces current active goal
            self.pending = reordered
            if self._active_goal_handle is not None and self._cancel_intent is None:
                self._cancel_intent = 'REORDER'
                self._active_goal_handle.cancel_goal_async()

        res.success = True
        res.message = 'Reordered queue'
        res.queue = [w.name for w in reordered]
        self.get_logger().info(f'Runtime reorder -> {res.queue}')
        return res

    def _on_start(self, _req: Trigger.Request, res: Trigger.Response):
        if not self.pending and not self.active:
            cfg = self._load_yaml(self.get_parameter('waypoints_file').value)
            self._load_initial_queue(cfg)
            self.outcomes.clear()
        self.mission_finished = False
        self.summary_logged = False
        self.mission_running = True
        res.success = True
        res.message = f'Mission running: {self._queue_names()}'
        return res

    def _on_abort(self, _req: Trigger.Request, res: Trigger.Response):
        self.mission_running = False
        self.mission_finished = True
        if self._active_goal_handle is not None:
            self._cancel_intent = 'USER_CANCEL'
            self._active_goal_handle.cancel_goal_async()
        res.success = True
        res.message = 'Mission aborted by service'
        return res


def main():
    rclpy.init()
    node = WaypointManagerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()

if __name__ == '__main__':
    main()

# ---------------- Runtime Service & Monitoring Reference ----------------
# Add waypoint (index: -1 = append at end, 0 = preempt active & run now, 1+ = insert after active):
#   ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'D', x: 3.0, y: 6.0, yaw: 0.0, index: 1}"
#   ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'Urgent', x: 2.0, y: 1.0, yaw: 0.0, index: 0}"
#   ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'End', x: 5.0, y: 0.0, yaw: 0.0, index: -1}"
#
# Cancel waypoint (specify name, or empty string '' to cancel the currently active waypoint):
#   ros2 service call /waypoints/cancel hrl_bot/srv/CancelWaypoint "{name: 'D'}"
#   ros2 service call /waypoints/cancel hrl_bot/srv/CancelWaypoint "{name: ''}"
#
# Reorder queue (must include all active + pending waypoint names):
#   ros2 service call /waypoints/reorder hrl_bot/srv/ReorderWaypoints "{ordered_names: ['A', 'C', 'B', 'Home']}"
#
# Start / restart or abort mission:
#   ros2 service call /waypoints/start std_srvs/srv/Trigger "{}"
#   ros2 service call /waypoints/abort std_srvs/srv/Trigger "{}"
#
# Change blocked-waypoint policy at runtime ('retry', 'skip', or 'abort') & watch status:
#   ros2 param set /waypoint_manager_node blocked_policy skip
#   ros2 topic echo /waypoints/status

# ---------------- Runtime Service & Monitoring Reference ----------------
# Add waypoint (index: -1 = append at end, 0 = preempt active & run now, 1+ = insert after active):
#   ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'D', x: 3.0, y: 6.0, yaw: 0.0, index: 1}"
#   ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'Urgent', x: 2.0, y: 1.0, yaw: 0.0, index: 0}"
#   ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'End', x: 5.0, y: 0.0, yaw: 0.0, index: -1}"
#
# Cancel waypoint (specify name, or empty string '' to cancel the currently active waypoint):
#   ros2 service call /waypoints/cancel hrl_bot/srv/CancelWaypoint "{name: 'D'}"
#   ros2 service call /waypoints/cancel hrl_bot/srv/CancelWaypoint "{name: ''}"
#
# Reorder queue (must include all active + pending waypoint names):
#   ros2 service call /waypoints/reorder hrl_bot/srv/ReorderWaypoints "{ordered_names: ['A', 'C', 'B', 'Home']}"
#
# Start / restart or abort mission:
#   ros2 service call /waypoints/start std_srvs/srv/Trigger "{}"
#   ros2 service call /waypoints/abort std_srvs/srv/Trigger "{}"
#
# Change blocked-waypoint policy at runtime ('retry', 'skip', or 'abort') & watch status:
#   ros2 param set /waypoint_manager_node blocked_policy skip
#   ros2 topic echo /waypoints/status
