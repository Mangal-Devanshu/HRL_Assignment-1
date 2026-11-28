import os

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


TASK_MAPS = {
    'a': 'map_a.yaml',
    'b': 'map_b.yaml',
    'c': 'map_c.yaml',
}


def _resolve_map_path(context, hrl_bot_share):
    map_arg = LaunchConfiguration('map').perform(context).strip()
    task_arg = LaunchConfiguration('task').perform(context).strip().lower()

    if map_arg:
        if os.path.isabs(map_arg) or os.path.sep in map_arg:
            map_path = os.path.abspath(os.path.expanduser(map_arg))
        else:
            fname = map_arg if map_arg.endswith('.yaml') else f'{map_arg}.yaml'
            map_path = os.path.join(hrl_bot_share, 'maps', fname)
    else:
        if task_arg not in TASK_MAPS:
            raise ValueError(
                f"Invalid task '{task_arg}'; expected one of {sorted(TASK_MAPS)}"
            )
        map_path = os.path.join(hrl_bot_share, 'maps', TASK_MAPS[task_arg])

    if not os.path.isfile(map_path):
        raise FileNotFoundError(f'Map YAML not found: {map_path}')
    return map_path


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

    task_arg = DeclareLaunchArgument(
        'task', default_value='a',
        description='Task map preset (a, b, or c); ignored if map is provided'
    )

    map_arg = DeclareLaunchArgument(
        'map', default_value='',
        description='Map filename in maps/ (e.g. map_b.yaml) or full path; overrides task'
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

    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', LaunchConfiguration('rviz_config')],
        condition = IfCondition(LaunchConfiguration('rviz')),
        parameters=[
            {'use_sim_time': LaunchConfiguration('use_sim_time')}
        ]
    )

    def _launch_localization(context):
        map_file_path = _resolve_map_path(context, hrl_bot)
        return [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(nav2_localization_launch_path),
                launch_arguments={
                    'use_sim_time': LaunchConfiguration('use_sim_time'),
                    'params_file': localization_param_path,
                    'map': map_file_path,
                }.items(),
            )
        ]

    localization_launch = OpaqueFunction(function=_launch_localization)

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
            task_arg,
            map_arg,
            localization_launch,
            navigation_launch,
            rviz_delayed
        ]
    )