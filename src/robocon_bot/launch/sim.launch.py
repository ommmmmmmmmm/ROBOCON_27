import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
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
        default_value='true',
        description='Launch RViz2 with Builder Robot sensor & arena configuration.',
    )
    world_arg = DeclareLaunchArgument(
        'world',
        default_value=os.path.join(pkg_robocon_bot, 'worlds', 'robocon_2027.sdf'),
        description='Path to the Gazebo SDF world file.',
    )
    spawn_x_arg = DeclareLaunchArgument('spawn_x', default_value='-5.15', description='Transporter spawn X (m).')
    spawn_y_arg = DeclareLaunchArgument('spawn_y', default_value='-5.277', description='Transporter spawn Y (m).')
    spawn_z_arg = DeclareLaunchArgument('spawn_z', default_value='0.02', description='Transporter spawn Z (m).')
    spawn_yaw_arg = DeclareLaunchArgument('spawn_yaw', default_value='1.5708', description='Transporter spawn yaw (rad).')

    spawn_builder_arg = DeclareLaunchArgument(
        'spawn_builder',
        default_value='true',
        description='Spawn the Dual-Chassis Builder Robot (BR) alongside the Transporter Robot (TR).',
    )
    builder_x_arg = DeclareLaunchArgument('builder_x', default_value='-4.35', description='Builder spawn X (m).')
    builder_y_arg = DeclareLaunchArgument('builder_y', default_value='-5.087', description='Builder spawn Y (m).')
    builder_z_arg = DeclareLaunchArgument('builder_z', default_value='0.02', description='Builder spawn Z (m).')
    builder_yaw_arg = DeclareLaunchArgument('builder_yaw', default_value='1.5708', description='Builder spawn yaw (rad).')

    auto_arg = DeclareLaunchArgument(
        'auto',
        default_value='true',
        description='Run autonomous Transporter + Builder Robot coordination.',
    )
    num_stacks_arg = DeclareLaunchArgument(
        'num_stacks',
        default_value='2',
        description='Number of 2-block stacks to deliver and place (1-4).',
    )
    num_sky_blocks_arg = DeclareLaunchArgument(
        'num_sky_blocks',
        default_value='1',
        description='Number of Sky Blocks to place on top of Earth Block towers (0-2).',
    )
    team_arg = DeclareLaunchArgument(
        'team',
        default_value='auto',
        description='Team side for autonomous mode: auto, red, or blue.',
    )
    speed_scale_arg = DeclareLaunchArgument(
        'speed_scale',
        default_value='2.5',
        description='Speed multiplier for autonomous Mecanum controllers (0.5-6.0).',
    )

    headless = LaunchConfiguration('headless')
    rviz_enabled = LaunchConfiguration('rviz')
    world_file = LaunchConfiguration('world')
    spawn_x = LaunchConfiguration('spawn_x')
    spawn_y = LaunchConfiguration('spawn_y')
    spawn_z = LaunchConfiguration('spawn_z')
    spawn_yaw = LaunchConfiguration('spawn_yaw')
    spawn_builder = LaunchConfiguration('spawn_builder')
    builder_x = LaunchConfiguration('builder_x')
    builder_y = LaunchConfiguration('builder_y')
    builder_z = LaunchConfiguration('builder_z')
    builder_yaw = LaunchConfiguration('builder_yaw')
    auto_enabled = LaunchConfiguration('auto')
    num_stacks = LaunchConfiguration('num_stacks')
    num_sky_blocks = LaunchConfiguration('num_sky_blocks')
    team = LaunchConfiguration('team')
    speed_scale = LaunchConfiguration('speed_scale')

    tr_xacro_file = os.path.join(pkg_robocon_bot, 'urdf', 'robocon_bot.urdf.xacro')
    tr_description_xml = xacro.process_file(tr_xacro_file).toxml()

    br_xacro_file = os.path.join(pkg_robocon_bot, 'urdf', 'builder_bot.urdf.xacro')
    br_description_xml = xacro.process_file(br_xacro_file).toxml()

    bridge_config = os.path.join(pkg_robocon_bot, 'config', 'bridge.yaml')
    rviz_config = os.path.join(pkg_robocon_bot, 'config', 'builder_rviz.rviz')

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

    # Transporter Robot (TR) state publisher & spawner
    robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'robot_description': tr_description_xml,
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

    # Builder Robot (BR) state publisher & spawner
    builder_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        namespace='builder',
        name='robot_state_publisher',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'frame_prefix': 'builder/',
            'robot_description': br_description_xml,
        }],
        remappings=[('/builder/tf', '/tf'), ('/builder/tf_static', '/tf_static')],
        condition=IfCondition(spawn_builder),
    )

    spawn_builder_node = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-name', 'builder_bot',
            '-topic', '/builder/robot_description',
            '-x', builder_x,
            '-y', builder_y,
            '-z', builder_z,
            '-Y', builder_yaw,
        ],
        output='screen',
        condition=IfCondition(spawn_builder),
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        parameters=[{'config_file': bridge_config}],
        output='screen',
    )

    rviz_cond = PythonExpression(["'", rviz_enabled, "' == 'true' and '", headless, "' != 'true'"])
    rviz = Node(
        package='rviz2',
        executable='rviz2',
        arguments=['-d', rviz_config],
        parameters=[{'use_sim_time': True}],
        output='screen',
        condition=IfCondition(rviz_cond),
    )

    auto_transfer = Node(
        package='robocon_bot',
        executable='auto_earth_transfer',
        name='auto_earth_transfer',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'num_stacks': ParameterValue(num_stacks, value_type=int),
            'num_sky_blocks': ParameterValue(num_sky_blocks, value_type=int),
            'team': team,
            'wait_for_builder': ParameterValue(spawn_builder, value_type=bool),
            'speed_scale': ParameterValue(speed_scale, value_type=float),
        }],
        condition=IfCondition(auto_enabled),
    )

    auto_builder_cond = PythonExpression(["'", auto_enabled, "' == 'true' and '", spawn_builder, "' == 'true'"])
    auto_builder = Node(
        package='robocon_bot',
        executable='auto_builder',
        name='auto_builder',
        output='screen',
        parameters=[{
            'use_sim_time': True,
            'num_stacks': ParameterValue(num_stacks, value_type=int),
            'num_sky_blocks': ParameterValue(num_sky_blocks, value_type=int),
            'team': team,
            'speed_scale': ParameterValue(speed_scale, value_type=float),
        }],
        condition=IfCondition(auto_builder_cond),
    )

    return LaunchDescription([
        SetEnvironmentVariable('GZ_PARTITION', f'robocon_{os.getpid()}'),
        headless_arg,
        rviz_arg,
        world_arg,
        spawn_x_arg,
        spawn_y_arg,
        spawn_z_arg,
        spawn_yaw_arg,
        spawn_builder_arg,
        builder_x_arg,
        builder_y_arg,
        builder_z_arg,
        builder_yaw_arg,
        auto_arg,
        num_stacks_arg,
        num_sky_blocks_arg,
        team_arg,
        speed_scale_arg,
        gz_sim,
        robot_state_publisher,
        spawn_robot,
        builder_state_publisher,
        spawn_builder_node,
        bridge,
        rviz,
        auto_transfer,
        auto_builder,
    ])
