#!/usr/bin/env python3
"""Independent sensor timeout watchdog and close-range directional ultrasonic E-stop gate."""

import math
from typing import Dict, List, Optional, Tuple

try:
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import LaserScan, PointCloud2, Range
    from std_msgs.msg import Bool, String
except ImportError:  # Allow pure-Python tests without ROS 2 sourced.
    Node = object
    Twist = None


US_SENSORS = ('front_left', 'front_right', 'rear_left', 'rear_right')


class SafetyGate:
    """Tracks sensor freshness and clamps close-range directional ultrasonic hazards."""

    def __init__(
        self,
        startup_grace_sec: float = 8.0,
        auto_recover: bool = True,
        us_estop_dist: float = 0.10,
        us_release_dist: float = 0.13,
        scan_timeout_sec: float = 1.5,
        odom_timeout_sec: float = 1.0,
        depth_timeout_sec: float = 2.0,
        us_timeout_sec: float = 1.5,
        require_depth: bool = True,
    ):
        self.startup_grace_sec = float(startup_grace_sec)
        self.auto_recover = bool(auto_recover)
        self.us_estop_dist = float(us_estop_dist)
        self.us_release_dist = max(float(us_release_dist), self.us_estop_dist + 0.01)

        self.timeouts: Dict[str, float] = {'scan': float(scan_timeout_sec), 'odom': float(odom_timeout_sec)}
        if require_depth:
            self.timeouts['depth'] = float(depth_timeout_sec)
        for name in US_SENSORS:
            self.timeouts[f'us_{name}'] = float(us_timeout_sec)

        self.last_rx: Dict[str, Optional[float]] = {k: None for k in self.timeouts}
        self.us_ranges: Dict[str, float] = {name: math.inf for name in US_SENSORS}
        self.cmds: Dict[str, Tuple[float, float, Optional[float]]] = {
            'cov': (0.0, 0.0, None),
            'nav': (0.0, 0.0, None),
        }
        self.boot_sec: Optional[float] = None
        self.fault_locked = False
        self.front_estop = False
        self.rear_estop = False

    def mark_sensor(self, key: str, now: float) -> None:
        if key in self.last_rx:
            self.last_rx[key] = now

    def update_us(self, sensor: str, range_m: float, now: float) -> None:
        if math.isnan(range_m):
            return
        self.mark_sensor(f'us_{sensor}', now)
        self.us_ranges[sensor] = float(range_m)

    def update_cmd(self, channel: str, vx: float, wz: float, now: float) -> None:
        self.cmds[channel] = (float(vx), float(wz), now)

    def _active_cmd(self, now: float) -> Optional[Tuple[float, float]]:
        for key, max_age in (('cov', 0.30), ('nav', 0.50)):
            vx, wz, rx_t = self.cmds[key]
            if rx_t is not None and (now - rx_t) <= max_age:
                return vx, wz
        return None

    def step(self, now: float) -> Tuple[bool, Optional[Tuple[float, float]], str, List[str], float, float]:
        """Return (lock_active, override_twist, state, faults, front_min, rear_min)."""
        if now <= 0.0:
            return False, None, 'WAIT_CLOCK', [], math.inf, math.inf

        if self.boot_sec is None:
            self.boot_sec = now
        in_grace = (now - self.boot_sec) < self.startup_grace_sec

        faults: List[str] = []
        for key, lim in self.timeouts.items():
            rx_t = self.last_rx[key]
            if rx_t is None:
                if not in_grace:
                    faults.append(f'{key}_missing')
            elif (now - rx_t) > lim:
                faults.append(f'{key}_timeout')

        if faults:
            self.fault_locked = True
        elif self.auto_recover:
            self.fault_locked = False

        valid = lambda v: v if (math.isfinite(v) and v >= 0.01) else math.inf
        front_min = min(valid(self.us_ranges['front_left']), valid(self.us_ranges['front_right']))
        rear_min = min(valid(self.us_ranges['rear_left']), valid(self.us_ranges['rear_right']))

        if front_min < self.us_estop_dist:
            self.front_estop = True
        elif front_min > self.us_release_dist:
            self.front_estop = False

        if rear_min < self.us_estop_dist:
            self.rear_estop = True
        elif rear_min > self.us_release_dist:
            self.rear_estop = False

        override: Optional[Tuple[float, float]] = None
        blocked_dir = 'NONE'
        if not self.fault_locked:
            cmd = self._active_cmd(now)
            if cmd is not None:
                vx, wz = cmd
                if self.front_estop and vx > 0.01:
                    override = (0.0, wz)
                    blocked_dir = 'FRONT'
                elif self.rear_estop and vx < -0.01:
                    override = (0.0, wz)
                    blocked_dir = 'REAR'

        state = 'FAULT_LOCKED' if self.fault_locked else (
            f'US_ESTOP_{blocked_dir}' if blocked_dir != 'NONE' else 'OK'
        )
        return self.fault_locked, override, state, faults, front_min, rear_min


class SafetyWatchdogNode(Node):
    """Bridges sensor timeouts to /safety/e_stop_lock and directional US stops to /cmd_vel_safety."""

    def __init__(self):
        super().__init__('safety_watchdog_node')

        defaults = {
            'rate_hz': 20.0,
            'startup_grace_sec': 8.0,
            'us_estop_dist': 0.10,
            'us_release_dist': 0.13,
            'scan_timeout_sec': 1.5,
            'odom_timeout_sec': 1.0,
            'depth_timeout_sec': 2.0,
            'us_timeout_sec': 1.5,
        }
        for name, val in defaults.items():
            self.declare_parameter(name, val)
        self.declare_parameter('auto_recover', True)
        self.declare_parameter('require_depth', True)

        self.gate = SafetyGate(
            startup_grace_sec=float(self.get_parameter('startup_grace_sec').value),
            auto_recover=bool(self.get_parameter('auto_recover').value),
            us_estop_dist=float(self.get_parameter('us_estop_dist').value),
            us_release_dist=float(self.get_parameter('us_release_dist').value),
            scan_timeout_sec=float(self.get_parameter('scan_timeout_sec').value),
            odom_timeout_sec=float(self.get_parameter('odom_timeout_sec').value),
            depth_timeout_sec=float(self.get_parameter('depth_timeout_sec').value),
            us_timeout_sec=float(self.get_parameter('us_timeout_sec').value),
            require_depth=bool(self.get_parameter('require_depth').value),
        )

        cloud_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=5
        )
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odometry/filtered', self._on_odom, 10)
        self.create_subscription(PointCloud2, '/camera/points_filtered', self._on_depth, cloud_qos)
        for sensor in US_SENSORS:
            self.create_subscription(
                Range, f'/us/{sensor}/range', lambda msg, s=sensor: self._on_us(s, msg), 10
            )
        self.create_subscription(Twist, '/cmd_vel_cov', lambda m: self._on_cmd('cov', m), 10)
        self.create_subscription(Twist, '/cmd_vel', lambda m: self._on_cmd('nav', m), 10)

        self.lock_pub = self.create_publisher(Bool, '/safety/e_stop_lock', 10)
        self.safety_cmd_pub = self.create_publisher(Twist, '/cmd_vel_safety', 10)
        self.status_pub = self.create_publisher(String, '/safety/status', 10)

        self._last_state = None
        self._ticks = 0
        hz = max(5.0, float(self.get_parameter('rate_hz').value))
        self.timer = self.create_timer(1.0 / hz, self._tick)
        self.get_logger().info(
            f'Safety watchdog ready: us_estop={self.gate.us_estop_dist:.2f}m '
            f'(release={self.gate.us_release_dist:.2f}m)'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _on_scan(self, msg):
        if msg.ranges:
            self.gate.mark_sensor('scan', self._now_sec())

    def _on_odom(self, msg):
        p = msg.pose.pose.position
        if math.isfinite(p.x) and math.isfinite(p.y):
            self.gate.mark_sensor('odom', self._now_sec())

    def _on_depth(self, _msg):
        self.gate.mark_sensor('depth', self._now_sec())

    def _on_us(self, sensor: str, msg):
        self.gate.update_us(sensor, float(msg.range), self._now_sec())

    def _on_cmd(self, channel: str, msg):
        self.gate.update_cmd(channel, float(msg.linear.x), float(msg.angular.z), self._now_sec())

    def _tick(self) -> None:
        lock_active, override, state, faults, front_min, rear_min = self.gate.step(self._now_sec())
        lock_msg = Bool()
        lock_msg.data = bool(lock_active)
        self.lock_pub.publish(lock_msg)

        if override is not None:
            tw = Twist()
            tw.linear.x = float(override[0])
            tw.angular.z = float(override[1])
            self.safety_cmd_pub.publish(tw)

        self._ticks += 1
        changed = state != self._last_state
        if changed:
            if lock_active:
                self.get_logger().error(f'SAFETY LOCK ACTIVE: faults={faults}')
            elif state.startswith('US_ESTOP_'):
                self.get_logger().warn(f'{state}: front={front_min:.2f}m rear={rear_min:.2f}m')
            elif self._last_state is not None:
                self.get_logger().info(f'Safety watchdog recovered -> {state}')
            self._last_state = state

        if changed or self._ticks % 10 == 0:
            smsg = String()
            smsg.data = (
                f'state={state} front={front_min:.2f}m rear={rear_min:.2f}m '
                f'faults={",".join(faults) or "none"}'
            )
            self.status_pub.publish(smsg)


def main():
    rclpy.init()
    node = SafetyWatchdogNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
