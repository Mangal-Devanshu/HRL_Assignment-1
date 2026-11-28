#!/usr/bin/env python3

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node

class CrossingObstacleNode(Node):

    def __init__(self):
        super().__init__("crossing_obstacle_node")
        self.declare_parameter('speed', 0.35)
        self.declare_parameter('half_period_sec', 6.5)

        self.speed = float(self.get_parameter('speed').value)
        self.half_period = float(self.get_parameter('half_period_sec').value)

        self.pub = self.create_publisher(Twist, "/model/crossing_obstacle/cmd_vel", 10)
        self.start_sec = None
        self.timer = self.create_timer(0.1, self._tick)

    def _tick(self):
        now = self.get_clock().now().nanoseconds * 1e-9

        if now <= 0.0:
            return
        
        if self.start_sec is None:
            self.start_sec = now

        phase = ((now - self.start_sec) // self.half_period) % 2
        msg = Twist()
        
        if phase == 0:
            msg.linear.x = self.speed
        else:
            msg.linear.x = -self.speed

        self.pub.publish(msg)

def main():
    rclpy.init()
    node = CrossingObstacleNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown() 

if __name__ == "__main__":
    main()   