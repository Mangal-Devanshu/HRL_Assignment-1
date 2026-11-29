import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch.launch_description_sources import PythonLaunchDescriptionSource

from launch_ros.actions import Node


TASK_SPAWNS = {
    'a': ('-6.0', '-3.0', '0.0'),
    'b': ('-8.5', '20.0', '0.0'),
    'c': ('-9.0', '-15.0', '0.0'),
}


def generate_launch_description():

    package_name = 'hrl_bot'

    use_sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true',
        description='Flag to enable use_sim_time'
    )
    use_sim_time = LaunchConfiguration('use_sim_time')

    rsp = IncludeLaunchDescription(
            PythonLaunchDescriptionSource([os.path.join(
                get_package_share_directory(package_name),'launch','rsp.launch.py' 
            )]), launch_arguments={'use_sim_time': use_sim_time}.items()
    )

    gazebo_package_name = 'ros_gz_sim'

    world_path = os.path.join(
        get_package_share_directory(package_name), 'worlds', 'hrl_world.sdf'
    )

    gazebo = IncludeLaunchDescription(
                PythonLaunchDescriptionSource([os.path.join(
                    get_package_share_directory(gazebo_package_name),'launch','gz_sim.launch.py'
                )]),launch_arguments={'gz_args': f'-r {world_path}'}.items()
    )

    task_arg = DeclareLaunchArgument(
        'task', default_value='a',
        description='Task spawn preset (a, b, or c); overridden by spawn_x/spawn_y/spawn_yaw'
    )
    spawn_x_arg = DeclareLaunchArgument(
        'spawn_x', default_value='',
        description='Optional X spawn override (defaults to task preset)'
    )
    spawn_y_arg = DeclareLaunchArgument(
        'spawn_y', default_value='',
        description='Optional Y spawn override (defaults to task preset)'
    )
    spawn_yaw_arg = DeclareLaunchArgument(
        'spawn_yaw', default_value='',
        description='Optional yaw spawn override (defaults to task preset)'
    )

    def _create_spawn(context):
        task_val = LaunchConfiguration('task').perform(context).strip().lower()
        if task_val not in TASK_SPAWNS:
            raise ValueError(
                f"Invalid task '{task_val}'; expected one of {sorted(TASK_SPAWNS)}"
            )
        def_x, def_y, def_yaw = TASK_SPAWNS[task_val]
        x = LaunchConfiguration('spawn_x').perform(context).strip() or def_x
        y = LaunchConfiguration('spawn_y').perform(context).strip() or def_y
        yaw = LaunchConfiguration('spawn_yaw').perform(context).strip() or def_yaw
        return [
            Node(
                package=gazebo_package_name,
                executable='create',
                arguments=[
                    '-topic', 'robot_description',
                    '-name', 'hrl_bot',
                    '-x', x,
                    '-y', y,
                    '-z', '0.01',
                    '-Y', yaw,
                ],
                output='screen',
            )
        ]

    spawn = OpaqueFunction(function=_create_spawn)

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
        parameters=[
            os.path.join(get_package_share_directory(package_name), 'config', 'ekf.yaml'),
            {'use_sim_time': use_sim_time},
        ],
    )

    us_range = Node(
        package='hrl_bot',
        executable='ultrasonic_range_node.py',
        parameters=[{'use_sim_time': use_sim_time}],
        output='screen'
    )

    depth_points = Node(
        package='hrl_bot',
        executable='depth_points_node.py',
        parameters=[{'use_sim_time': use_sim_time}],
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
            '/model/crossing_obstacle/cmd_vel@geometry_msgs/msg/Twist]ignition.msgs.Twist',
        ],
        remappings=[('/cmd_vel', '/cmd_vel_out')],
        output='screen'
    )

    pkg_share = get_package_share_directory(package_name)
    twist_mux_node = Node(
        package='twist_mux',
        executable='twist_mux',
        output='screen',
        remappings=[('/cmd_vel_out', '/cmd_vel_out')],
        parameters=[
            {'use_sim_time': use_sim_time},
            os.path.join(pkg_share, 'config', 'twist_mux_topics.yaml'),
            os.path.join(pkg_share, 'config', 'twist_mux_locks.yaml'),
        ],
    )

    safety_watchdog = Node(
        package='hrl_bot',
        executable='safety_watchdog_node.py',
        output='screen',
        parameters=[
            os.path.join(pkg_share, 'config', 'safety_watchdog.yaml'),
            {'use_sim_time': use_sim_time},
        ],
    )

    return LaunchDescription(
        [
            use_sim_time_arg,
            task_arg,
            spawn_x_arg,
            spawn_y_arg,
            spawn_yaw_arg,
            rsp,
            gazebo,
            spawn,
            color_bridge,
            depth_bridge,
            clock_bridge,
            twist_mux_node,
            safety_watchdog,
            ekf,
            us_range,
            depth_points,
        ]
    )


# # Task A: waypoint room (the defaults)
# ros2 launch hrl_bot launch_sim.launch.py

# # Task B: branching corridor
# ros2 launch hrl_bot launch_sim.launch.py task:=b

# # Task C: coverage corridor
# ros2 launch hrl_bot launch_sim.launch.py task:=c