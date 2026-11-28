#!/usr/bin/env python3
import math
import os

import py_trees
import yaml
import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from action_msgs.msg import GoalStatus
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist
from nav2_msgs.action import NavigateToPose
from nav2_msgs.srv import ClearEntireCostmap
from py_trees.behaviour import Behaviour
from py_trees.common import Access, Status
from py_trees.composites import Selector, Sequence
from sensor_msgs.msg import LaserScan, Range
from std_msgs.msg import String


class WaitForNav2Ready(Behaviour):
    """Wait until AMCL localized pose and Nav2 action server are available."""

    def __init__(self, name: str, node: 'BranchExplorerNode'):
        super().__init__(name)
        self.node = node
        self.logged = False

    def update(self) -> Status:
        if self.node.amcl_ready and self.node.nav_client.server_is_ready():
            return Status.SUCCESS
        if not self.logged:
            self.node.get_logger().info(
                'Waiting for /amcl_pose and navigate_to_pose...'
            )
            self.logged = True
        return Status.RUNNING


class ClearCostmapsBehaviour(Behaviour):
    """Clear local and global Nav2 costmaps before retrying blocked navigation."""

    def __init__(self, name: str, node: 'BranchExplorerNode', timeout_sec: float = 3.0):
        super().__init__(name)
        self.node = node
        self.timeout_sec = float(timeout_sec)
        self._futures = []
        self._deadline = 0.0

    def initialise(self):
        self._futures = []
        self._deadline = self.node.now_sec() + self.timeout_sec
        self.node.get_logger().info(f'[{self.name}] Clearing local & global costmaps')
        req = ClearEntireCostmap.Request()
        for client in self.node.clear_costmap_clients:
            if client.service_is_ready():
                self._futures.append(client.call_async(req))

    def update(self) -> Status:
        if all(f.done() for f in self._futures) or self.node.now_sec() >= self._deadline:
            return Status.SUCCESS
        return Status.RUNNING


class NavigateToPoseBehaviour(Behaviour):
    """Send a Nav2 NavigateToPose goal and optionally detect blocked branches."""

    def __init__(
        self,
        name: str,
        node: 'BranchExplorerNode',
        pose_xyz_yaw,
        check_branch_block: bool = False,
        stall_timeout_sec: float = 20.0,
    ):
        super().__init__(name)
        self.node = node
        self.target_x = float(pose_xyz_yaw[0])
        self.target_y = float(pose_xyz_yaw[1])
        self.target_yaw = float(pose_xyz_yaw[2])
        self.check_branch_block = check_branch_block
        self.stall_timeout_sec = float(stall_timeout_sec)

        self._sent = False
        self._done_status = None
        self._goal_handle = None
        self._cancel_requested = False
        self._best_dist = None
        self._anchor_xy = None
        self._anchor_yaw = None
        self._last_progress_sec = 0.0
        self._block_streak = 0

    @staticmethod
    def _yaw_from_quat(q) -> float:
        siny = 2.0 * (q.w * q.z + q.x * q.y)
        cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        return math.atan2(siny, cosy)

    def initialise(self):
        self._sent = False
        self._done_status = None
        self._goal_handle = None
        self._cancel_requested = False
        self._best_dist = None
        self._anchor_xy = None
        self._anchor_yaw = None
        self._last_progress_sec = self.node.now_sec()
        self._block_streak = 0

        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = self.target_x
        goal.pose.pose.position.y = self.target_y
        goal.pose.pose.orientation.z = math.sin(self.target_yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(self.target_yaw / 2.0)

        self.node.get_logger().info(
            f'[{self.name}] -> ({self.target_x:.2f}, {self.target_y:.2f}, yaw={self.target_yaw:.2f})'
        )
        fut = self.node.nav_client.send_goal_async(
            goal, feedback_callback=self._on_feedback
        )
        fut.add_done_callback(self._on_goal_response)
        self._sent = True

    def _on_feedback(self, fb_msg):
        fb = fb_msg.feedback
        pos = fb.current_pose.pose.position
        yaw = self._yaw_from_quat(fb.current_pose.pose.orientation)
        xy_dist = math.hypot(self.target_x - pos.x, self.target_y - pos.y)
        raw_dist = float(fb.distance_remaining)
        dist = (
            raw_dist
            if (math.isfinite(raw_dist) and (raw_dist > 0.01 or xy_dist <= 0.35))
            else xy_dist
        )

        if self._anchor_xy is None:
            self._anchor_xy = (pos.x, pos.y)
            self._anchor_yaw = yaw

        progressed = False
        if self._best_dist is None or dist < (self._best_dist - 0.05):
            self._best_dist = dist
            self._anchor_xy = (pos.x, pos.y)
            self._anchor_yaw = yaw
            progressed = True

        moved = math.hypot(pos.x - self._anchor_xy[0], pos.y - self._anchor_xy[1])
        if not progressed and moved >= 0.35 and dist <= (self._best_dist + 2.5):
            self._anchor_xy = (pos.x, pos.y)
            self._anchor_yaw = yaw
            progressed = True

        dyaw = abs(math.atan2(math.sin(yaw - self._anchor_yaw), math.cos(yaw - self._anchor_yaw)))
        if not progressed and xy_dist <= 0.35 and dyaw >= 0.10:
            self._anchor_yaw = yaw
            progressed = True

        if progressed:
            self._last_progress_sec = self.node.now_sec()

    def _on_goal_response(self, future):
        handle = future.result()
        if not handle.accepted:
            self.node.get_logger().warn(f'[{self.name}] Goal rejected by Nav2')
            self._done_status = Status.FAILURE
            return
        self._goal_handle = handle
        if self._cancel_requested:
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(self._on_result)

    def _on_result(self, future):
        status = future.result().status
        if status == GoalStatus.STATUS_SUCCEEDED:
            self._done_status = Status.SUCCESS
        else:
            self.node.get_logger().warn(
                f'[{self.name}] Nav2 ended with status={status}'
            )
            self._done_status = Status.FAILURE

    def _request_cancel(self, reason: str):
        if self._cancel_requested:
            return
        self._cancel_requested = True
        self.node.get_logger().warn(f'[{self.name}] {reason}; canceling goal')
        if self._goal_handle is not None:
            self._goal_handle.cancel_goal_async()

    def update(self) -> Status:
        if self._done_status is not None:
            return self._done_status

        now = self.node.now_sec()
        if (
            self.stall_timeout_sec > 0.0
            and (now - self._last_progress_sec) > self.stall_timeout_sec
        ):
            self._request_cancel(
                f'Stalled > {self.stall_timeout_sec:.1f}s at pos={self.node.current_xy} best_dist={self._best_dist}'
            )

        if self.check_branch_block and not self._cancel_requested:
            dist_to_goal = self.node.distance_to(self.target_x, self.target_y)
            if (
                dist_to_goal is not None
                and dist_to_goal > self.node.blocked_min_goal_dist
                and self.node.is_corridor_blocked_ahead()
            ):
                self._block_streak += 1
                if self._block_streak >= self.node.blocked_confirm_scans:
                    self._request_cancel(
                        'Full-width obstacle detected ahead inside branch'
                    )
            else:
                self._block_streak = 0

        return Status.RUNNING

    def terminate(self, new_status: Status):
        if new_status == Status.INVALID and self._goal_handle is not None and not self._cancel_requested:
            self._cancel_requested = True
            self._goal_handle.cancel_goal_async()


class SafeBackoutBehaviour(Behaviour):
    """Back straight out briefly only if robot already entered a narrow blocked branch."""

    def __init__(
        self,
        name: str,
        node: 'BranchExplorerNode',
        junction_y: float,
        duration_sec: float,
        speed: float,
    ):
        super().__init__(name)
        self.node = node
        self.junction_y = float(junction_y)
        self.duration_sec = float(duration_sec)
        self.speed = abs(float(speed))
        self.end_sec = 0.0
        self.skip = False

    def initialise(self):
        self.skip = (
            self.node.current_xy is None
            or abs(self.node.current_xy[1] - self.junction_y) <= 0.65
        )
        self.end_sec = self.node.now_sec() + self.duration_sec
        if self.skip:
            self.node.get_logger().info(
                f'[{self.name}] Still in main corridor; skipping backout'
            )
        else:
            self.node.get_logger().info(
                f'[{self.name}] Backing out of blocked branch for up to {self.duration_sec:.1f}s'
            )

    def update(self) -> Status:
        if self.skip:
            return Status.SUCCESS
        in_corridor = (
            self.node.current_xy is not None
            and abs(self.node.current_xy[1] - self.junction_y) <= 0.45
        )
        if self.node.now_sec() >= self.end_sec or self.node.rear_blocked() or in_corridor:
            self.node.publish_stop()
            return Status.SUCCESS

        twist = Twist()
        twist.linear.x = -self.speed
        self.node.cmd_pub.publish(twist)
        return Status.RUNNING

    def terminate(self, new_status: Status):
        self.node.publish_stop()


class RecordBranchOutcome(Behaviour):
    """Record branch exploration outcome on the py_trees Blackboard."""

    def __init__(self, name: str, node: 'BranchExplorerNode', branch_name: str, outcome: str):
        super().__init__(name)
        self.node = node
        self.branch_name = branch_name
        self.outcome = outcome
        self.bb = self.attach_blackboard_client(name=name)
        self.bb.register_key(key='outcomes', access=Access.WRITE)

    def update(self) -> Status:
        try:
            outcomes = dict(self.bb.outcomes)
        except KeyError:
            outcomes = {}
        outcomes[self.branch_name] = self.outcome
        self.bb.outcomes = outcomes
        self.node.get_logger().info(f'Branch "{self.branch_name}" -> {self.outcome}')
        self.node.publish_status(f'{self.branch_name}:{self.outcome}')
        return Status.SUCCESS


class ReportMissionSummary(Behaviour):
    """Log final per-branch results and return SUCCESS once Home is reached."""

    def __init__(self, name: str, node: 'BranchExplorerNode', tree_root: Behaviour):
        super().__init__(name)
        self.node = node
        self.tree_root = tree_root
        self.bb = self.attach_blackboard_client(name=name)
        self.bb.register_key(key='outcomes', access=Access.READ)

    def update(self) -> Status:
        try:
            outcomes = dict(self.bb.outcomes)
        except KeyError:
            outcomes = {}
        self.node.get_logger().info('=== Branching Corridor Mission COMPLETED ===')
        for bname, status in outcomes.items():
            self.node.get_logger().info(f'  - {bname}: {status}')
        self.node.get_logger().info(
            '\n' + py_trees.display.ascii_tree(self.tree_root, show_status=True)
        )
        self.node.publish_status(f'COMPLETED outcomes={outcomes}')
        return Status.SUCCESS


class BranchExplorerNode(Node):
    """ROS 2 host node ticking the py_trees branching corridor behavior tree."""

    def __init__(self):
        super().__init__('branch_explorer_bt')

        default_cfg = os.path.join(
            get_package_share_directory('hrl_bot'), 'config', 'branches.yaml'
        )
        self.declare_parameter('branches_file', default_cfg)
        cfg = self._load_yaml(self.get_parameter('branches_file').value)

        self.blocked_scan_dist = float(cfg.get('blocked_scan_dist_m', 1.05))
        self.blocked_min_goal_dist = float(cfg.get('blocked_min_goal_dist_m', 1.2))
        self.blocked_cone_half = float(cfg.get('blocked_cone_half_rad', 0.30))
        self.blocked_confirm_scans = int(cfg.get('blocked_confirm_scans', 3))
        self.stall_timeout_sec = float(cfg.get('branch_stall_timeout_sec', 20.0))
        self.backup_sec = float(cfg.get('recovery_backup_sec', 2.0))
        self.backup_speed = float(cfg.get('recovery_backup_speed', 0.20))

        self.amcl_ready = False
        self.current_xy = None
        self.latest_scan = None
        self.rear_ranges = {'rear_left': math.inf, 'rear_right': math.inf}

        self.nav_client = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.clear_costmap_clients = [
            self.create_client(
                ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap'
            ),
            self.create_client(
                ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap'
            ),
        ]
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/branch_mission/status', 10)

        self.create_subscription(
            PoseWithCovarianceStamped, '/amcl_pose', self._on_amcl, 10
        )
        self.create_subscription(
            LaserScan, '/scan', self._on_scan, qos_profile_sensor_data
        )
        for sensor in ('rear_left', 'rear_right'):
            self.create_subscription(
                Range,
                f'/us/{sensor}/range',
                lambda msg, s=sensor: self._on_rear_range(s, msg),
                10,
            )

        self.tree = self._build_tree(cfg)
        self.tree.setup(timeout=5.0)
        self.mission_done = False

        self.get_logger().info(
            'Initialized py_trees mission:\n'
            + py_trees.display.ascii_tree(self.tree.root)
        )
        self.timer = self.create_timer(0.2, self._tick_tree)

    def _load_yaml(self, path: str) -> dict:
        with open(path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f) or {}

    def _build_tree(self, cfg: dict) -> py_trees.trees.BehaviourTree:
        root = Sequence(name='BranchingCorridorMission', memory=True)
        root.add_child(WaitForNav2Ready('WaitForNav2Ready', self))

        for b in cfg.get('branches', []):
            bname = str(b['name'])
            kind = str(b.get('kind', 'goal'))
            junction = b['junction']
            goal = b['goal']
            exit_yaw = float(b.get('exit_yaw', 0.0))
            exit_pose = [junction[0], junction[1], exit_yaw]
            success_label = 'DEAD_END_EXPLORED' if kind == 'dead_end' else 'EXPLORED'

            explore_seq = Sequence(
                name=f'Explore_{bname}',
                memory=True,
                children=[
                    NavigateToPoseBehaviour(
                        f'GoJunction_{bname}',
                        self,
                        junction,
                        stall_timeout_sec=self.stall_timeout_sec,
                    ),
                    NavigateToPoseBehaviour(
                        f'Enter_{bname}',
                        self,
                        goal,
                        check_branch_block=True,
                        stall_timeout_sec=self.stall_timeout_sec,
                    ),
                    RecordBranchOutcome(
                        f'Mark_{bname}_{success_label}', self, bname, success_label
                    ),
                    NavigateToPoseBehaviour(
                        f'ExitToCorridor_{bname}',
                        self,
                        exit_pose,
                        stall_timeout_sec=self.stall_timeout_sec,
                    ),
                ],
            )

            recover_seq = Sequence(
                name=f'Recover_{bname}',
                memory=True,
                children=[
                    RecordBranchOutcome(
                        f'Mark_{bname}_BLOCKED_SKIPPED',
                        self,
                        bname,
                        'BLOCKED_SKIPPED',
                    ),
                    SafeBackoutBehaviour(
                        f'BackOut_{bname}',
                        self,
                        junction[1],
                        self.backup_sec,
                        self.backup_speed,
                    ),
                    NavigateToPoseBehaviour(
                        f'ReturnCorridor_{bname}',
                        self,
                        exit_pose,
                        stall_timeout_sec=self.stall_timeout_sec,
                    ),
                ],
            )

            branch_selector = Selector(
                name=f'Handle_{bname}',
                memory=True,
                children=[explore_seq, recover_seq],
            )
            root.add_child(branch_selector)

        home = cfg.get('home', {'name': 'b_home', 'x': 0.0, 'y': 0.0, 'yaw': 3.14})
        home_pose = [home['x'], home['y'], home.get('yaw', 0.0)]
        home_name = home.get('name', 'b_home')
        return_home_selector = Selector(
            name=f'Handle_ReturnHome_{home_name}',
            memory=True,
            children=[
                NavigateToPoseBehaviour(
                    f'ReturnHome_{home_name}',
                    self,
                    home_pose,
                    stall_timeout_sec=max(35.0, self.stall_timeout_sec),
                ),
                Sequence(
                    name=f'Recover_ReturnHome_{home_name}',
                    memory=True,
                    children=[
                        ClearCostmapsBehaviour(f'ClearCostmaps_{home_name}', self),
                        NavigateToPoseBehaviour(
                            f'ReturnHome_{home_name}_Retry',
                            self,
                            home_pose,
                            stall_timeout_sec=max(40.0, self.stall_timeout_sec),
                        ),
                    ],
                ),
            ],
        )
        root.add_child(return_home_selector)
        root.add_child(ReportMissionSummary('ReportMissionSummary', self, root))
        return py_trees.trees.BehaviourTree(root=root)

    def now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_amcl(self, msg: PoseWithCovarianceStamped):
        self.amcl_ready = True
        p = msg.pose.pose.position
        self.current_xy = (float(p.x), float(p.y))

    def _on_scan(self, msg: LaserScan):
        self.latest_scan = msg

    def _on_rear_range(self, name: str, msg: Range):
        if math.isfinite(msg.range):
            self.rear_ranges[name] = float(msg.range)

    def distance_to(self, x: float, y: float):
        if self.current_xy is None:
            return None
        return math.hypot(x - self.current_xy[0], y - self.current_xy[1])

    def is_corridor_blocked_ahead(self) -> bool:
        """True only when every ray in [-cone, +cone] is blocked (< blocked_scan_dist)."""
        scan = self.latest_scan
        if scan is None or scan.angle_increment <= 0.0:
            return False
        cone_rays = []
        for i, r in enumerate(scan.ranges):
            ang = scan.angle_min + i * scan.angle_increment
            if abs(ang) <= self.blocked_cone_half:
                if math.isnan(r) or r < scan.range_min:
                    continue
                cone_rays.append(
                    math.inf if not math.isfinite(r) or r > scan.range_max else r
                )
        return len(cone_rays) >= 5 and max(cone_rays) < self.blocked_scan_dist

    def rear_blocked(self) -> bool:
        return min(self.rear_ranges.values()) < 0.35

    def publish_stop(self):
        self.cmd_pub.publish(Twist())

    def publish_status(self, text: str):
        msg = String()
        msg.data = text
        self.status_pub.publish(msg)

    def _tick_tree(self):
        if self.mission_done:
            return
        self.tree.tick()
        status = self.tree.root.status
        if status == Status.SUCCESS:
            self.mission_done = True
            self.publish_stop()
        elif status == Status.FAILURE:
            self.mission_done = True
            self.publish_stop()
            self.get_logger().error('Branching corridor mission FAILED')


def main():
    rclpy.init()
    node = BranchExplorerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.publish_stop()
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
