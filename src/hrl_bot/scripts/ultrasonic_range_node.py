#!/usr/bin/env python3
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data, QoSProfile, ReliabilityPolicy, HistoryPolicy   
from sensor_msgs.msg import LaserScan, Range
from builtin_interfaces.msg import Time

class UltraSonicRangeNode(Node):
    def __init__(self):
        super().__init__("ultrasonic_range_node")

        self.declare_parameter('sensors',['front_left', 'front_right', 'rear_left', 'rear_right'])
        self.declare_parameter('min_range', 0.02)
        self.declare_parameter('max_range', 4.0)
        self.declare_parameter('field_of_view', 0.30)
        self.declare_parameter('no_echo_value', 'max')

        self.min_r = self.get_parameter('min_range').value
        self.max_r = self.get_parameter('max_range').value
        self.fov = float(self.get_parameter('field_of_view').value)
        self.no_echo = self.get_parameter('no_echo_value').value

        self.pubs = {}
        self.subs = []

        range_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )

        for name in self.get_parameter('sensors').value:
            self.pubs[name] = self.create_publisher(
                Range, f'/us/{name}/range', range_qos)
            self.subs.append(self.create_subscription(
                LaserScan, f'/us/{name}',
                lambda msg, n=name: self.on_scan(n,msg),
                qos_profile_sensor_data
            ))

        self.get_logger().info(f'converting {len(self.pubs)} ultrasonic to Range')

    def on_scan(self, name, scan):
        valid = [r for r in scan.ranges
                 if math.isfinite(r) and self.min_r <= r <= self.max_r]
        
        out = Range()
        out.header = scan.header
        out.radiation_type = Range.ULTRASOUND
        out.field_of_view = self.fov
        out.min_range = float(self.min_r)
        out.max_range = float(self.max_r)

        if valid:
            out.range = float(min(valid))
        elif self.no_echo == 'inf':
            out.range = math.inf
        else:
            out.range = float(self.max_r)

        self.pubs[name].publish(out)


def main():
    rclpy.init()
    node = UltraSonicRangeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()

if __name__ == '__main__':
    main()