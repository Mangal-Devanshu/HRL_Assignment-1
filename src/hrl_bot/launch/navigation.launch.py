import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription,DeclareLaunchArgument,TimerAction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node

def generate_launch_description():
    
    hrl_bot = get_package_share_directory('hrl_bot')

    rviz_launch_arg = DeclareLaunchArgument(
        'rviz', default_value='true',
        description='To Open RViz'
    )
    rviz_config_arg = DeclareLaunchArgument(
        'rviz_config', default_value=os.path.join(
            hrl_bot,'rviz', 'navigation.rviz',
        ),
        description='RViz Config file'
    )


    slam_time_arg = DeclareLaunchArgument(
        'use_sim_time', default_value='true',
        description="Flag to enable use_sim_time"
    )

    nav2_localization_launch_path = os.path.join(
        get_package_share_directory('nav2_bringup'),
        'launch',
        'localization_launch.py'
    )

    nav2_navigation_launch_path = os.path.join(
        get_package_share_directory('nav2_bringup'),
        'launch',
        'navigation_launch.py'
    )

    localization_param_path = os.path.join(
        hrl_bot, 'config','amcl_localization.yaml'
    )

    navigation_param_path = os.path.join(
        hrl_bot, 'config', 'navigation.yaml'
    )

    map_file_path = os.path.join(
        hrl_bot, 'maps' , 'map_a.yaml'
    )

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        condition = IfCondition(LaunchConfiguration('rviz')),
        parameters=[
            {'use_sim_time': LaunchConfiguration('use_sim_time')}
        ]
    )

    localization_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            nav2_localization_launch_path
        ),
        launch_arguments={
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'params_file': localization_param_path,
            'map' : map_file_path,
        }.items()
    )

    navigation_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            nav2_navigation_launch_path
        ),
        launch_arguments={
            'use_sim_time': LaunchConfiguration('use_sim_time'),
            'params_file': navigation_param_path,
        }.items()
    )

    rviz_delayed = TimerAction(period=8.0, actions=[rviz_node])

    return LaunchDescription(
        [
            rviz_config_arg,
            rviz_launch_arg,
            slam_time_arg,
            localization_launch,
            navigation_launch,
            rviz_delayed
        ]
    )