import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node

def generate_launch_description():

    package_name = 'hrl_bot'

    rsp = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([os.path.join(
                get_package_share_directory(package_name),'launch','rsp.launch.py' 
            )]), launch_arguments={'use_sim_time' : 'true'}.items()
    )

    gazebo_package_name = 'ros_gz_sim'

    world_path = os.path.join(
        get_package_share_directory(package_name), 'worlds', 'test_warehouse.sdf'
    )

    gazebo = IncludeLaunchDescription(
                PythonLaunchDescriptionSource([os.path.join(
                    get_package_share_directory(gazebo_package_name),'launch','gz_sim.launch.py'
                )]),launch_arguments={'gz_args': f'-r {world_path}'}.items()
    )

    spawn = Node(
        package=gazebo_package_name,
        executable='create',
        arguments=['-topic','robot_description','-name','hrl_bot','-z','0.00'],
        output='screen'
    )

    color_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        name='color_image_bridge',
        arguments=['/camera/image'],
        output='screen'
    )

    depth_bridge = Node(
        package='ros_gz_image',
        executable='image_bridge',
        name='depth_image_bridge',
        arguments=['/camera/depth_image'],
        output='screen'
    )

    ekf = Node(
        package='robot_localization',
        executable='ekf_node',
        name='ekf_filter_node',
        output='screen',
        parameters=[os.path.join(get_package_share_directory(package_name), 'config', 'ekf.yaml')],
    )

    us_range = Node(
        package='hrl_bot',
        executable='ultrasonic_range_node.py',
        parameters=[{'use_sim_time': True}],
        output='screen'
    )

    clock_bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/clock@rosgraph_msgs/msg/Clock[ignition.msgs.Clock',
            '/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
            '/odom@nav_msgs/msg/Odometry[ignition.msgs.Odometry',
            # '/tf@tf2_msgs/msg/TFMessage[ignition.msgs.Pose_V',
            '/joint_states@sensor_msgs/msg/JointState[ignition.msgs.Model',
            '/scan@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
            '/scan/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[ignition.msgs.CameraInfo',
            # '/camera/points@sensor_msgs/msg/PointCloud2[ignition.msgs.PointCloudPacked',
            '/imu@sensor_msgs/msg/Imu[ignition.msgs.IMU',
            '/us/front_left@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
            '/us/front_right@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
            '/us/rear_left@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
            '/us/rear_right@sensor_msgs/msg/LaserScan[ignition.msgs.LaserScan',
        ],
        output='screen'
    )

    return LaunchDescription(
        [
            rsp,
            gazebo,
            spawn,
            color_bridge,
            depth_bridge,
            clock_bridge,
            ekf,
            us_range,
        ]
    )