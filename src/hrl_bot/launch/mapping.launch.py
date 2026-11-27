import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.conditions import IfCondition

from launch.launch_description_sources import PythonLaunchDescriptionSource

def generate_launch_description():

    hrl_bot = get_package_share_directory('hrl_bot')

    # spawn_x_arg = DeclareLaunchArgument('spawn_x', default_value='-6.0')
    # spawn_y_arg = DeclareLaunchArgument('spawn_y', default_value='-3.0')

    # launch_sim = IncludeLaunchDescription(
    #     PythonLaunchDescriptionSource(os.path.join(hrl_bot, 'launch', 'launch_sim.launch.py')),
    #     launch_arguments={
    #         'spawn_x': LaunchConfiguration('spawn_x'),
    #         'spawn_y': LaunchConfiguration('spawn_y'),
    #     }.items()
    # )


    rviz_launch_arg = DeclareLaunchArgument(
        'rviz', default_value='true',
        description='Whether to launch RViz'
    )

    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config', default_value=os.path.join(
            hrl_bot, 'rviz', 'mapping.rviz'
        ),
        description='Path to RViz configuration file'
    )

    sim_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true',
        description='Whether to use simulation time'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        condition=IfCondition(LaunchConfiguration('rviz')),
        parameters=[
            {'use_sim_time': LaunchConfiguration('use_sim_time')},
        ],
        additional_env={'LIBGL_ALWAYS_SOFTWARE': '1'},
    )

    interactive_marker_config = os.path.join(
        get_package_share_directory('interactive_marker_twist_server'), 'config', 'linear.yaml'
    )

    interactive_marker_twist_server_node = Node(
        package='interactive_marker_twist_server',
        executable='marker_server',
        name='twist_server_node',
        parameters=[interactive_marker_config],
        output='screen',
    )

    slam_toolbox_launch = os.path.join(
        get_package_share_directory('slam_toolbox'), 'launch', 'online_async_launch.py'
    )

    slam_toolbox_params_path = os.path.join(
        hrl_bot, 'config', 'slam_toolbox_mapping.yaml'
    )

    slam = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(slam_toolbox_launch),
        launch_arguments={
            'slam_params_file': slam_toolbox_params_path,
            'use_sim_time': LaunchConfiguration('use_sim_time'),
        }.items()
    )

    rviz_delayed = TimerAction(period=5.0, actions=[rviz_node])

    return LaunchDescription([
        # spawn_x_arg,
        # spawn_y_arg,
        # launch_sim,
        rviz_launch_arg,
        rviz_config_arg,
        sim_time_arg,
        slam,
        rviz_delayed,
        # interactive_marker_twist_server_node,
    ])

#ros2 run nav2_map_server map_saver_cli -f ~/HRL_Assignment-1/src/hrl_bot/maps/map_c