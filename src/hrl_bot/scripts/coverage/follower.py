"""Differential-drive lookahead segment follower, safe U-turn lock, and ultrasonic speed gating."""

import math
from typing import Callable, Mapping, Optional, Tuple

from .grid_planner import Point2D, wrap_angle
from .obstacle_avoidance import ReactiveAvoidance


class VelocityController:
    """Computes (linear_x, angular_z) commands to track coverage segments safely."""

    def __init__(
        self,
        cruise_speed: float,
        turn_speed: float,
        lookahead_dist: float,
        wp_tol: float,
        us_stop_dist: float,
    ):
        self.cruise_speed = cruise_speed
        self.turn_speed = turn_speed
        self.lookahead_dist = lookahead_dist
        self.wp_tol = wp_tol
        self.us_stop_dist = us_stop_dist
        self.uturn_dir: Optional[float] = None

    def reset_turn(self) -> None:
        """Clear any locked 180-degree U-turn direction between segments."""
        self.uturn_dir = None

    def turn_angular_vel(
        self,
        yaw_err: float,
        scan,
        scan_offset: Tuple[float, float, float],
        avoidance: ReactiveAvoidance,
    ) -> float:
        """Compute bounded angular velocity with safe U-turn direction locking."""
        if abs(yaw_err) > 2.2:
            if self.uturn_dir is None:
                fallback = 1.0 if yaw_err >= 0.0 else -1.0
                self.uturn_dir = avoidance.safe_uturn_sign(scan, scan_offset, fallback)
            return self.uturn_dir * self.turn_speed
        if abs(yaw_err) <= 1.5:
            self.uturn_dir = None
        return max(-self.turn_speed, min(self.turn_speed, 1.4 * yaw_err))

    def compute_cmd(
        self,
        pose: Tuple[float, float, float],
        start_pt: Point2D,
        target_pt: Point2D,
        apply_wall_repulsion: bool,
        reverse: bool,
        turn_thresh: float,
        tol: Optional[float],
        scan,
        scan_offset: Tuple[float, float, float],
        us_front: Mapping[str, float],
        us_rear: Mapping[str, float],
        wall_dist_fn: Callable[[float, float], float],
        avoidance: ReactiveAvoidance,
    ) -> Tuple[bool, float, float]:
        """Follow segment using lookahead steering and sensor clearance; return (reached, vx, wz)."""
        rx, ry, ryaw = pose
        tx, ty = target_pt
        sx, sy = start_pt
        seg_dx, seg_dy = tx - sx, ty - sy
        seg_len = math.hypot(seg_dx, seg_dy)
        tol_eff = self.wp_tol if tol is None else tol
        dist_to_end = math.hypot(tx - rx, ty - ry)
        if dist_to_end <= tol_eff:
            return True, 0.0, 0.0

        if seg_len > 1e-3:
            ux, uy = seg_dx / seg_len, seg_dy / seg_len
            raw_proj = (rx - sx) * ux + (ry - sy) * uy
            perp = abs(-(rx - sx) * uy + (ry - sy) * ux)
            if raw_proj >= seg_len - min(0.05, tol_eff) and perp <= max(tol_eff, 0.16):
                return True, 0.0, 0.0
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

        if abs(yaw_err) > turn_thresh:
            wz = self.turn_angular_vel(yaw_err, scan, scan_offset, avoidance)

            if (
                reverse
                and abs(yaw_err) <= 2.1
                and dist_to_end > 0.25
                and wall_dist_fn(rx, ry) < 0.54
                and min(us_rear.values()) >= self.us_stop_dist + 0.10
            ):
                vx = -0.20
            else:
                vx = 0.0
            return False, vx, wz

        self.uturn_dir = None
        repel = (
            avoidance.side_wall_repulsion(scan, scan_offset)
            if (apply_wall_repulsion and not reverse)
            else 0.0
        )
        wz = max(-self.turn_speed, min(self.turn_speed, 1.2 * yaw_err + repel))
        speed_cap = min(self.cruise_speed, 0.22) if reverse else self.cruise_speed
        vx = speed_cap * max(0.35, math.cos(yaw_err))
        us_min = min(us_rear.values()) if reverse else min(us_front.values())
        if us_min < self.us_stop_dist:
            vx = 0.0
        elif us_min < self.us_stop_dist + 0.15:
            vx = min(vx, 0.12)
        return False, (-vx if reverse else vx), wz

    def check_us_early_reach(
        self,
        pose: Tuple[float, float, float],
        seg: dict,
        us_front: Mapping[str, float],
        us_rear: Mapping[str, float],
    ) -> bool:
        """Treat near-goal ultrasonic proximity as segment completion after >=0.15m progress."""
        if seg['kind'] not in ('SHIFT', 'LANE'):
            return False
        rev_seg = bool(seg.get('reverse', False))
        us_dir_min = min(us_rear.values()) if rev_seg else min(us_front.values())
        dist_rem = math.hypot(seg['end'][0] - pose[0], seg['end'][1] - pose[1])
        dist_prog = math.hypot(pose[0] - seg['start'][0], pose[1] - seg['start'][1])
        return (
            dist_rem <= (0.18 if seg['kind'] == 'SHIFT' else 0.24)
            and us_dir_min < self.us_stop_dist + 0.02
            and dist_prog >= 0.15
        )
