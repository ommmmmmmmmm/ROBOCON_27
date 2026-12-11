import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
import xacro


def generate_launch_description():
    pkg_robocon_bot = get_package_share_directory('robocon_bot')
    pkg_ros_gz_sim = get_package_share_directory('ros_gz_sim')

    headless_arg = DeclareLaunchArgument(
        'headless',
        default_value='false',
        description='Run Gazebo Sim server headless without GUI.',
    )
    rviz_arg = DeclareLaunchArgument(
        'rviz',
        default_value='false',
        description='Launch RViz2 alongside Gazebo.',
    )
    world_arg = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(pkg_robocon_bot, 'worlds', 'robocon_2027.sdf'),
        description='Path to the Gazebo SDF world file.',
    )
    spawn_x_arg = DeclareLaunchArgument('spawn_x', default_value='-5.15', description='Robot spawn X (m).')
    spawn_y_arg = DeclareLaunchArgument('spawn_y', default_value='-5.15', description='Robot spawn Y (m).')
    spawn_z_arg = DeclareLaunchArgument('spawn_z', default_value='0.02', description='Robot spawn Z (m).')
    spawn_yaw_arg = DeclareLaunchArgument('spawn_yaw', default_value='1.5708', description='Robot spawn yaw (rad).')

    headless = LaunchConfiguration('headless')
    rviz_enabled = LaunchConfiguration('rviz')
    world_file = LaunchConfiguration('world')
    spawn_x = LaunchConfiguration('spawn_x')
    spawn_y = LaunchConfiguration('spawn_y')
    spawn_z = LaunchConfiguration('spawn_z')
    spawn_yaw = LaunchConfiguration('spawn_yaw')

    xacro_file = os.path.join(pkg_robocon_bot, 'urdf', 'robocon_bot.urdf.xacro')
    robot_description_xml = xacro.process_file(xacro_file).toxml()

    bridge_config = os.path.join(pkg_robocon_bot, 'config', 'bridge.yaml')

    gz_args = PythonExpression([
        "'-r -s ' + '", world_file, "' if '", headless, "' == 'true' else '-r ' + '", world_file, "'"
    ])

    gz_sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(pkg_ros_gz_sim, 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={
            'gz_args': gz_args,
            'on_exit_shutdown': 'true',
        }.items(),
    )

    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': robot_description_xml,
        }],
    )

    spawn_robot = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'robocon_bot',
            '-topic', 'robot_description',
            '-x', spawn_x,
            '-y', spawn_y,
            '-z', spawn_z,
            '-Y', spawn_yaw,
        ],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config}],
        output='screen',
    )

    rviz = Node(
        package='rviz2',
        executable='rviz2',
        output='screen',
        condition=IfCondition(rviz_enabled),
    )

    return LaunchDescription([
        headless_arg,
        rviz_arg,
        world_arg,
        spawn_x_arg,
        spawn_y_arg,
        spawn_z_arg,
        spawn_yaw_arg,
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        bridge,
        rviz,
    ])
