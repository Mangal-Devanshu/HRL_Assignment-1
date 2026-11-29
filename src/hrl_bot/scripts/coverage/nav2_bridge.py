"""Nav2 NavigateToPose batching and execution helper for Hybrid TRANSIT and RETURN legs."""

import math
from typing import List, Optional, Sequence, Tuple

try:
    from action_msgs.msg import GoalStatus
    from geometry_msgs.msg import PoseStamped
    from nav2_msgs.action import NavigateToPose
    from nav2_msgs.srv import ClearEntireCostmap
    from rclpy.action import ActionClient
except ImportError:  # Allow pure-Python unit tests when ROS/Nav2 is not sourced.
    GoalStatus = None
    PoseStamped = None
    NavigateToPose = None
    ClearEntireCostmap = None
    ActionClient = None

from .grid_planner import wrap_angle, yaw_from_quat


def _seg_yaw(seg: dict) -> float:
    dx = seg['end'][0] - seg['start'][0]
    dy = seg['end'][1] - seg['start'][1]
    return math.atan2(dy, dx) if math.hypot(dx, dy) > 1e-4 else 0.0


def compute_nav2_batch(
    segments: Sequence[dict],
    seg_idx: int,
    home_pose: Optional[Tuple[float, float, float]],
) -> Tuple[int, Tuple[float, float, float], str]:
    """Collapse consecutive TRANSIT or RETURN segments into one (end_idx, (x, y, yaw), kind)."""
    kind = segments[seg_idx]['kind']
    if kind == 'RETURN':
        end_idx = len(segments) - 1
        if home_pose is not None:
            return end_idx, home_pose, 'RETURN'
        last = segments[end_idx]
        return end_idx, (last['end'][0], last['end'][1], _seg_yaw(last)), 'RETURN'

    cid = segments[seg_idx].get('cell_id')
    end_idx = seg_idx
    while (
        end_idx + 1 < len(segments)
        and segments[end_idx + 1]['kind'] == 'TRANSIT'
        and segments[end_idx + 1].get('cell_id') == cid
    ):
        end_idx += 1

    gx, gy = segments[end_idx]['end']
    gyaw = _seg_yaw(segments[end_idx])
    if end_idx + 1 < len(segments):
        nxt = segments[end_idx + 1]
        if nxt['kind'] != 'SHIFT' or not nxt.get('reverse'):
            # Align along non-reversing next segment only if heading stays clear of perpendicular wall spin.
            nxt_yaw = _seg_yaw(nxt)
            if abs(wrap_angle(nxt_yaw - gyaw)) <= 0.75:
                gyaw = nxt_yaw
    return end_idx, (gx, gy, gyaw), 'TRANSIT'


class Nav2GoalExecutor:
    """Manages async Nav2 NavigateToPose goals with costmap-clear retry and stall timeouts."""

    def __init__(
        self,
        node,
        wait_timeout_sec: float = 5.0,
        stall_timeout_sec: float = 25.0,
        goal_timeout_sec: float = 120.0,
        max_retries: int = 1,
    ):
        if ActionClient is None or NavigateToPose is None:
            raise RuntimeError('Nav2GoalExecutor requires ROS 2 rclpy.action and nav2_msgs')

        self.node = node
        self.wait_timeout_sec = wait_timeout_sec
        self.stall_timeout_sec = stall_timeout_sec
        self.goal_timeout_sec = goal_timeout_sec
        self.max_retries = max_retries

        self.nav_client = ActionClient(node, NavigateToPose, 'navigate_to_pose')
        self.clear_clients = [
            node.create_client(ClearEntireCostmap, '/local_costmap/clear_entirely_local_costmap'),
            node.create_client(ClearEntireCostmap, '/global_costmap/clear_entirely_global_costmap'),
        ]

        self.active = False
        self.start_idx = 0
        self.end_idx = 0
        self.goal_pose = (0.0, 0.0, 0.0)
        self.kind = ''
        self.cell_id = 0

        self._attempt_id = 0
        self._failures = 0
        self._wait_start_sec = 0.0
        self._goal_start_sec = 0.0
        self._goal_sent = False
        self._goal_handle = None
        self._canceling = False
        self._cancel_deadline = 0.0
        self._cancel_reason = ''
        self._clearing = False
        self._clear_futures: List[object] = []
        self._clear_deadline = 0.0
        self._terminal_status: Optional[str] = None
        self._terminal_reason = ''

        self._best_dist: Optional[float] = None
        self._anchor_xy: Optional[Tuple[float, float]] = None
        self._anchor_yaw = 0.0
        self._last_progress_sec = 0.0

    def reset(self) -> None:
        """Invalidate any in-flight batch tracking and reset to IDLE."""
        self._attempt_id += 1
        self.active = False
        self._goal_sent = False
        self._goal_handle = None
        self._canceling = False
        self._cancel_reason = ''
        self._clearing = False
        self._clear_futures = []
        self._terminal_status = None
        self._terminal_reason = ''
        self._failures = 0
        self._best_dist = None
        self._anchor_xy = None

    def cancel_active(self) -> None:
        """Best-effort cancel of an active Nav2 goal before shutdown or handoff."""
        if self._goal_handle is not None and not self._canceling:
            try:
                self._goal_handle.cancel_goal_async()
            except Exception:
                pass
        self.reset()

    def start_batch(
        self,
        start_idx: int,
        end_idx: int,
        goal_pose: Tuple[float, float, float],
        kind: str,
        cell_id: int,
        now: float,
    ) -> None:
        """Begin executing a collapsed TRANSIT or RETURN batch via Nav2 NavigateToPose."""
        self.reset()
        self.active = True
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.goal_pose = goal_pose
        self.kind = kind
        self.cell_id = cell_id
        self._wait_start_sec = now

    def _reset_attempt_progress(self, now: float, pose: Tuple[float, float, float]) -> None:
        self._best_dist = math.hypot(self.goal_pose[0] - pose[0], self.goal_pose[1] - pose[1])
        self._anchor_xy = (pose[0], pose[1])
        self._anchor_yaw = pose[2]
        self._last_progress_sec = now
        self._goal_start_sec = now

    def _update_progress(
        self,
        now: float,
        px: float,
        py: float,
        pyaw: float,
        fb_remaining: Optional[float],
    ) -> None:
        xy_dist = math.hypot(self.goal_pose[0] - px, self.goal_pose[1] - py)
        dist = (
            float(fb_remaining)
            if (fb_remaining is not None and math.isfinite(fb_remaining) and (fb_remaining > 0.01 or xy_dist <= 0.35))
            else xy_dist
        )
        if self._anchor_xy is None:
            self._anchor_xy = (px, py)
            self._anchor_yaw = pyaw
            self._best_dist = dist
            self._last_progress_sec = now
            return

        progressed = False
        if self._best_dist is None or dist < (self._best_dist - 0.05):
            self._best_dist = dist
            self._anchor_xy = (px, py)
            self._anchor_yaw = pyaw
            progressed = True

        moved = math.hypot(px - self._anchor_xy[0], py - self._anchor_xy[1])
        if not progressed and moved >= 0.35 and dist <= (self._best_dist + 2.5):
            self._anchor_xy = (px, py)
            self._anchor_yaw = pyaw
            progressed = True

        if not progressed and xy_dist <= 0.35 and abs(wrap_angle(pyaw - self._anchor_yaw)) >= 0.10:
            self._anchor_yaw = pyaw
            progressed = True

        if progressed:
            self._last_progress_sec = now

    def _send_goal(self, now: float, pose: Tuple[float, float, float]) -> None:
        self._attempt_id += 1
        attempt_id = self._attempt_id
        self._goal_sent = True
        self._goal_handle = None
        self._canceling = False
        self._cancel_reason = ''
        self._terminal_status = None
        self._terminal_reason = ''
        self._reset_attempt_progress(now, pose)

        gx, gy, gyaw = self.goal_pose
        goal = NavigateToPose.Goal()
        goal.pose = PoseStamped()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.node.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(gx)
        goal.pose.pose.position.y = float(gy)
        goal.pose.pose.orientation.z = math.sin(0.5 * gyaw)
        goal.pose.pose.orientation.w = math.cos(0.5 * gyaw)

        fut = self.nav_client.send_goal_async(
            goal,
            feedback_callback=lambda fb, aid=attempt_id: self._on_feedback(aid, fb),
        )
        fut.add_done_callback(lambda f, aid=attempt_id: self._on_goal_response(aid, f))

    def _on_feedback(self, attempt_id: int, fb_msg) -> None:
        if attempt_id != self._attempt_id or not self.active:
            return
        fb = fb_msg.feedback
        pos = fb.current_pose.pose.position
        yaw = yaw_from_quat(fb.current_pose.pose.orientation)
        now = self.node.get_clock().now().nanoseconds * 1e-9
        self._update_progress(now, float(pos.x), float(pos.y), yaw, float(fb.distance_remaining))

    def _on_goal_response(self, attempt_id: int, future) -> None:
        if attempt_id != self._attempt_id or not self.active:
            return
        try:
            handle = future.result()
        except Exception as exc:
            self._mark_failure(f'EXCEPTION:{exc}')
            return
        if not handle.accepted:
            self._mark_failure('REJECTED')
            return
        self._goal_handle = handle
        if self._canceling:
            handle.cancel_goal_async()
        handle.get_result_async().add_done_callback(lambda f, aid=attempt_id: self._on_result(aid, f))

    def _on_result(self, attempt_id: int, future) -> None:
        if attempt_id != self._attempt_id or not self.active:
            return
        try:
            status = future.result().status
        except Exception as exc:
            self._mark_failure(f'RESULT_EXCEPTION:{exc}')
            return
        if status == GoalStatus.STATUS_SUCCEEDED:
            self._terminal_status = 'SUCCEEDED'
        else:
            self._mark_failure(self._cancel_reason or f'STATUS_{status}')

    def _mark_failure(self, reason: str) -> None:
        self._failures += 1
        self._terminal_status = 'FAILED'
        self._terminal_reason = reason
        self._goal_sent = False
        self._goal_handle = None
        self._canceling = False

    def _start_costmap_clear_retry(self, now: float) -> None:
        self._terminal_status = None
        self._clearing = True
        self._clear_futures = []
        self._clear_deadline = now + 1.5
        req = ClearEntireCostmap.Request()
        for client in self.clear_clients:
            if client.service_is_ready():
                self._clear_futures.append(client.call_async(req))

    def step(self, now: float, pose: Tuple[float, float, float]) -> Tuple[str, Optional[str]]:
        """Advance Nav2 batch state machine once; returns (status, detail_msg)."""
        if not self.active:
            return 'IDLE', None

        if self._clearing:
            if all(f.done() for f in self._clear_futures) or now >= self._clear_deadline:
                self._clearing = False
                if self.nav_client.server_is_ready():
                    self._send_goal(now, pose)
                else:
                    self._terminal_status = 'FAILED'
                    self._terminal_reason = 'NAV2_SERVER_UNAVAILABLE'
                    self._failures = self.max_retries + 1
            return 'WAITING', None

        if self._terminal_status == 'SUCCEEDED':
            gx, gy, _ = self.goal_pose
            kind = self.kind
            self.reset()
            return 'SUCCEEDED', f'Nav2 finished {kind} -> ({gx:.2f}, {gy:.2f})'

        if self._terminal_status == 'FAILED':
            if self._failures <= self.max_retries:
                self._start_costmap_clear_retry(now)
                return 'WAITING', 'RETRY_CLEAR'
            reason = self._terminal_reason
            self.reset()
            return 'FAILED', reason

        if not self._goal_sent:
            if self.nav_client.server_is_ready():
                self._send_goal(now, pose)
                return 'WAITING', 'SENT'
            if (now - self._wait_start_sec) >= self.wait_timeout_sec:
                self.reset()
                return 'FAILED', 'NAV2_SERVER_UNAVAILABLE'
            return 'WAITING', 'WAIT_SERVER'

        self._update_progress(now, pose[0], pose[1], pose[2], None)

        if self._canceling:
            if now >= self._cancel_deadline:
                self._mark_failure(self._cancel_reason or 'CANCEL_TIMEOUT')
            return 'WAITING', None

        stalled = self.stall_timeout_sec > 0.0 and (now - self._last_progress_sec) > self.stall_timeout_sec
        timed_out = self.goal_timeout_sec > 0.0 and (now - self._goal_start_sec) > self.goal_timeout_sec
        if stalled or timed_out:
            reason = 'STALLED' if stalled else 'TIMEOUT'
            if self._goal_handle is not None:
                self._canceling = True
                self._cancel_reason = reason
                self._cancel_deadline = now + 3.0
                self._goal_handle.cancel_goal_async()
            elif (now - self._goal_start_sec) > 5.0:
                self._mark_failure('NO_GOAL_HANDLE')

        return 'WAITING', None
