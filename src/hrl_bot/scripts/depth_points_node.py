#!/usr/bin/env python3
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import (
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from sensor_msgs.msg import CameraInfo, Image, PointCloud2, PointField


class DepthPointsNode(Node):
    """Project depth images to a downsampled, ground-filtered PointCloud2."""

    def __init__(self):
        super().__init__('depth_points_node')

        self.declare_parameter('depth_topic', '/camera/depth_image')
        self.declare_parameter('info_topic', '/camera/camera_info')
        self.declare_parameter('output_topic', '/camera/points_filtered')
        self.declare_parameter('output_frame', 'camera_link')
        self.declare_parameter('publish_hz', 8.0)
        self.declare_parameter('stride', 4)
        self.declare_parameter('min_range', 0.30)
        self.declare_parameter('max_range', 3.5)
        self.declare_parameter('min_height', 0.06)
        self.declare_parameter('max_height', 0.75)
        self.declare_parameter('camera_height', 0.14)
        self.declare_parameter('clear_horizon_range', 3.4)

        self.depth_topic = self.get_parameter('depth_topic').value
        self.info_topic = self.get_parameter('info_topic').value
        self.output_topic = self.get_parameter('output_topic').value
        self.output_frame = self.get_parameter('output_frame').value
        self.publish_hz = float(self.get_parameter('publish_hz').value)
        self.stride = max(1, int(self.get_parameter('stride').value))
        self.min_range = float(self.get_parameter('min_range').value)
        self.max_range = float(self.get_parameter('max_range').value)
        self.min_height = float(self.get_parameter('min_height').value)
        self.max_height = float(self.get_parameter('max_height').value)
        self.camera_height = float(self.get_parameter('camera_height').value)
        self.clear_horizon_range = float(
            self.get_parameter('clear_horizon_range').value
        )

        self.min_period_ns = (
            int(1e9 / self.publish_hz) if self.publish_hz > 0.0 else 0
        )
        self.last_stamp_ns = None

        # Intrinsics and precomputed normalized pixel grid cached on (w, h, K)
        self.intrinsics = None
        self.grid_key = None
        self.u_norm = None
        self.v_norm = None

        self.fields = [
            PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
        ]

        cloud_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        self.pub = self.create_publisher(PointCloud2, self.output_topic, cloud_qos)
        self.info_sub = self.create_subscription(
            CameraInfo, self.info_topic, self.on_info, qos_profile_sensor_data
        )
        self.depth_sub = self.create_subscription(
            Image, self.depth_topic, self.on_depth, qos_profile_sensor_data
        )

        self.get_logger().info(
            f'Publishing filtered depth cloud {self.depth_topic} -> {self.output_topic}'
        )

    def on_info(self, msg: CameraInfo):
        fx = float(msg.k[0])
        fy = float(msg.k[4])
        cx = float(msg.k[2])
        cy = float(msg.k[5])
        if fx > 0.0 and fy > 0.0:
            self.intrinsics = (fx, fy, cx, cy)

    def _ensure_grid(self, height: int, width: int):
        key = (height, width, self.stride, self.intrinsics)
        if key == self.grid_key:
            return
        fx, fy, cx, cy = self.intrinsics
        us = np.arange(0, width, self.stride, dtype=np.float32)
        vs = np.arange(0, height, self.stride, dtype=np.float32)
        u_grid, v_grid = np.meshgrid(us, vs)
        self.u_norm = (u_grid - cx) / fx
        self.v_norm = (v_grid - cy) / fy
        self.grid_key = key

    def _decode_depth(self, msg: Image):
        endian = '>' if msg.is_bigendian else '<'
        if msg.encoding == '32FC1':
            dt = np.dtype(f'{endian}f4')
            cols = msg.step // dt.itemsize
            arr = np.frombuffer(msg.data, dtype=dt).reshape((msg.height, cols))
            return arr[: msg.height, : msg.width][:: self.stride, :: self.stride]
        if msg.encoding == '16UC1':
            dt = np.dtype(f'{endian}u2')
            cols = msg.step // dt.itemsize
            arr = np.frombuffer(msg.data, dtype=dt).reshape((msg.height, cols))
            sub = arr[: msg.height, : msg.width][:: self.stride, :: self.stride]
            return sub.astype(np.float32) * 0.001
        self.get_logger().warn(
            f'Unsupported depth encoding: {msg.encoding}', throttle_duration_sec=5.0
        )
        return None

    def on_depth(self, msg: Image):
        if self.intrinsics is None:
            return

        stamp_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if (
            self.last_stamp_ns is not None
            and stamp_ns >= self.last_stamp_ns
            and (stamp_ns - self.last_stamp_ns) < self.min_period_ns
        ):
            return
        self.last_stamp_ns = stamp_ns

        depth = self._decode_depth(msg)
        if depth is None:
            return

        self._ensure_grid(msg.height, msg.width)

        # Optical (+Z fwd, +X right, +Y down) -> camera_link (+X fwd, +Y left, +Z up)
        finite = np.isfinite(depth)
        safe_depth = np.where(finite, depth, 0.0)
        y_cam = -self.u_norm * safe_depth
        z_cam = -self.v_norm * safe_depth
        z_ground = z_cam + self.camera_height

        obs_mask = (
            finite
            & (safe_depth >= self.min_range)
            & (safe_depth <= self.max_range)
            & (z_ground >= self.min_height)
            & (z_ground <= self.max_height)
        )

        # Emit beyond-obstacle_max_range points on near-horizontal rays so Nav2 clears free space
        horizon_clear = (
            (~obs_mask)
            & (np.abs(self.v_norm) <= 0.02)
            & (np.isposinf(depth) | (finite & (safe_depth > self.max_range)))
        )

        pts_obs = np.column_stack(
            (safe_depth[obs_mask], y_cam[obs_mask], z_cam[obs_mask])
        )
        if np.any(horizon_clear):
            dc = self.clear_horizon_range
            u_clr = self.u_norm[horizon_clear]
            v_clr = self.v_norm[horizon_clear]
            pts_clr = np.column_stack(
                (np.full(u_clr.shape, dc, dtype=np.float32), -u_clr * dc, -v_clr * dc)
            )
            pts = np.vstack((pts_obs, pts_clr)).astype(np.float32, copy=False)
        else:
            pts = pts_obs.astype(np.float32, copy=False)

        cloud = PointCloud2()
        cloud.header.stamp = msg.header.stamp
        cloud.header.frame_id = self.output_frame
        cloud.height = 1
        cloud.width = int(pts.shape[0])
        cloud.fields = self.fields
        cloud.is_bigendian = False
        cloud.point_step = 12
        cloud.row_step = 12 * cloud.width
        cloud.is_dense = True
        cloud.data = pts.tobytes()

        self.pub.publish(cloud)


def main():
    rclpy.init()
    node = DepthPointsNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
 