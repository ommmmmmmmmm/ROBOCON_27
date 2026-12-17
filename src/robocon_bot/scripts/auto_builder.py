#!/usr/bin/env python3
"""Autonomous Dual-Chassis Builder Robot (BR) controller for ABU Robocon 2027.

Upgraded with:
  1. LiDAR Stack Detection & TR Error Compensation (/builder/scan):
     Detects the actual (x, y) center of the 2-high Earth Block stack in the Transfer Area
     and dynamically adjusts BR's pickup trajectory to compensate for any TR placement offset.
  2. Non-Guessing Dual-Tier Grasp Verification & Automatic Retry Recovery:
     Fuses 4 tactile fork-pad contact sensors (/builder/contact/*), recessed lower/upper
     ToF sensors (/builder/grip_lower, /builder/grip_upper), and fork joint widths
     (/builder/joint_states) to physically prove BOTH distinct Earth Blocks are gripped;
     backs out, re-scans, and re-grasps automatically if either block is missed.
  3. RGB Camera Building Spot Tile Detection (/builder/camera/image_raw):
     Segments the 500x500 mm green Building Spot tiles on Level 1 & Level 2 and projects the
     detected tile center onto the platform plane to refine final stack placement.
  4. Stabilized Counter-Lowering Dual-Chassis Level 2 Climb:
     Counter-lowers the forklift as the inner chassis jacks up (keeping CG 27 cm lower) and
     syncs wheel speed with inner slide speed for rock-solid, zero-drop 300 mm climbing.
  5. High-speed navigation, actuation, and pipelined TR<->BR coordination.
"""

from dataclasses import dataclass
import json
import math

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from ros_gz_interfaces.msg import Contacts
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def s_curve_axis(vel: float, acc: float, v_des: float, a_max: float, j_max: float, dt: float) -> tuple[float, float]:
    """Advance 1-axis velocity toward v_des under acceleration and jerk bounds without overshoot."""
    dv = v_des - vel
    if abs(dv) < 1e-4 and abs(v_des) < 1e-4 and abs(vel) < 0.015:
        return 0.0, 0.0
    a_stop = math.sqrt(2.0 * j_max * abs(dv)) if abs(dv) > 1e-6 else 0.0
    a_lim = min(a_max, a_stop)
    a_want = clamp(dv / max(dt, 0.04), -a_lim, a_lim)
    j_step = j_max * dt
    a_next = clamp(a_want, acc - j_step, acc + j_step)
    a_next = clamp(a_next, -a_max, a_max)
    v_next = vel + a_next * dt
    if (v_des - vel) * (v_des - v_next) < 0.0 and abs(dv) < 0.05:
        v_next = v_des
        a_next = 0.0
    return v_next, a_next


def rpy_from_quaternion(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def rot_matrix_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


@dataclass
class Step:
    kind: str
    label: str
    x0: float = 0.0
    y0: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.80
    corner_speed: float = 0.0
    tol: float = 0.05
    yaw_tol: float = 0.045
    match_yaw: bool = True
    stop_at_end: bool = True
    reverse: bool = False
    lift: float = 0.0
    clamp_pos: float = 0.0
    wait_sec: float = 0.20
    carrying: bool = False
    deploy_startup: bool = False
    gentle_accel: bool = False
    target_z: float = 0.90
    wall_x: float = -1.50
    flag_value: bool = False
    stack_id: int = 0
    go_to_l2: bool = False
    spot_x: float = 0.0
    spot_y: float = 0.0
    block_type: str = 'earth'
    use_tof_stop: bool = False


class AutoBuilder(Node):
    """High-speed, holonomic Mecanum Dual-Chassis Builder Robot controller."""

    GRIP_OFFSET = 0.443       # builder_bot base_footprint -> centered 350mm block in deployed forks
    LIDAR_X_LOCAL = 0.000     # lidar_link x offset on gantry center bridge
    CAM_X_LOCAL = 0.240       # mast_x (0.225) + 0.015 (camera mounted on telescopic mast head)
    CAM_Z_LOCAL = 1.158       # mast base (0.105) + 0.545 + cam_mast (0.490) + 0.018 (camera joint z)
    CAM_PITCH = 0.480         # rad downward pitch of camera_link
    CAM_HFOV = 1.250          # rad horizontal FOV
    WHEEL_RADIUS = 0.068
    ENCODER_CPR = 2048.0      # quadrature ticks per wheel revolution

    CLAMP_OPEN = 0.000        # 472 mm inner pad-to-pad opening (6.1 cm clearance per side on 350 mm block)
    CLAMP_APPROACH = 0.000
    CLAMP_EARTH = 0.132       # unsaturated high-stiffness dual-tier grip (270 N < 380 N) with strong self-centering
    CLAMP_SKY = 0.178         # unsaturated grip on 200 mm Sky Block (contact at 0.136 m -> ~160 N)
    EARTH_BLOCK_HEIGHT = 0.350
    SKY_CLEARANCE = 0.100     # 10 cm vertical clearance above Earth Block stack top before lowering Sky Block
    LIFT_FLOOR = 0.000
    LIFT_SKY_PICKUP = -0.040  # centers lower fork (0.120 m) on 200 mm Sky Block COM (0.100 m)
    LIFT_PLACE = 0.015        # soft touchdown height to avoid cantilever jacking while clamped
    LIFT_CARRY = 0.150        # low CG carry height on flat L1/L2 (clears 8 cm dividers)
    LIFT_RAMP = 0.200         # clears ramp bottom transition
    LIFT_CLIMB_L2 = 0.380     # clears 300 mm L2 vertical wall by 8 cm (raised only when squared at wall)

    FORK_DEPLOY_STOWED = -0.275  # stowed inside Rule 11.5 700x700x700 mm box before match start
    FORK_DEPLOY_OUT = 0.000      # deployed forward for pickup & stacking
    CAM_MAST_STOWED = 0.000      # stowed inside 700 mm start height & <=1200 mm L2 climb envelope
    CAM_MAST_DEPLOYED = 0.490    # raised 1.158 m high-angle vantage on L1/L2

    CONTACT_MAX_AGE = 0.25    # pad contact expires if no fresh contact message within 250 ms
    VERIFY_DWELL_SEC = 0.15   # continuous confirmation dwell required before passing check
    VERIFY_TIMEOUT_SEC = 0.80 # max wait for 2-block confirmation before triggering retry

    # Dual-Chassis 2-Stage Telescopic Slide & Inner Lift setpoints (zero-overlap open-bay gantry)
    INNER_LIFT_STOWED = 0.040   # stowed 4 cm clear above ground for normal driving
    INNER_LIFT_JACK = -0.342    # lifts Outer Chassis +34.2 cm straight up onto L2 (+4.2 cm margin)
    INNER_LIFT_BRIDGE = -0.300  # sets Outer Front Wheels gently onto L2 (z = 0.90 m)
    INNER_SLIDE_HOME = 0.000
    INNER_SLIDE_FRONT = -0.185  # places Outer Front Wheels 6 cm onto L2 while CG stays inside 0.32x0.28m skid
    INNER_SLIDE_FULL = -0.490   # glides all 4 Outer Wheels (rear wheel 4.5 cm on L2) before retracting Inner Chassis

    def __init__(self) -> None:
        super().__init__('auto_builder')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('team', 'auto')
        self.declare_parameter('num_stacks', 2)
        self.declare_parameter('num_sky_blocks', 1)
        self.declare_parameter('start_delay', 0.15)
        self.declare_parameter('speed_scale', 2.5)

        self.team_param = str(self.get_parameter('team').value).lower()
        self.num_stacks = int(clamp(int(self.get_parameter('num_stacks').value), 1, 4))
        raw_sky_blocks = int(self.get_parameter('num_sky_blocks').value)
        if raw_sky_blocks > 1:
            self.get_logger().warn(
                f'num_sky_blocks={raw_sky_blocks} requested, capping to 1 until L2->L1 descent is supported.'
            )
        self.num_sky_blocks = min(int(clamp(raw_sky_blocks, 0, 1)), self.num_stacks)
        self.start_delay = float(self.get_parameter('start_delay').value)
        self.speed_scale = float(clamp(float(self.get_parameter('speed_scale').value), 0.5, 6.0))

        # Pose & sensor states
        self.has_pose = False
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0

        self.has_imu = False
        self.imu_pitch = 0.0

        self.has_scan = False
        self.latest_scan: LaserScan | None = None
        self.last_scan_time = -1.0
        self.min_front_range = 12.0

        self.has_lower_grip = False
        self.lower_grip_range = 9.9
        self.has_upper_grip = False
        self.upper_grip_range = 9.9

        self.has_camera = False
        self.latest_image: np.ndarray | None = None
        self.img_width = 320
        self.img_height = 240

        self.sensors_logged = False

        self.has_joints = False
        self.actual_lift = 0.080
        self.actual_left_clamp = 0.0
        self.actual_right_clamp = 0.0
        self.actual_left_upper_clamp = 0.0
        self.actual_right_upper_clamp = 0.0
        self.actual_inner_mid_slide = 0.0
        self.actual_inner_slide = 0.0
        self.actual_inner_lift = self.INNER_LIFT_STOWED
        self.actual_fork_deploy = self.FORK_DEPLOY_STOWED
        self.actual_camera_mast = self.CAM_MAST_STOWED
        self.wheel_rad = {'fl': 0.0, 'fr': 0.0, 'rl': 0.0, 'rr': 0.0}
        self.wheel_vel = {'fl': 0.0, 'fr': 0.0, 'rl': 0.0, 'rr': 0.0}

        # Actuator command states (smoothly slewed)
        self.cmd_lift = 0.080
        self.target_lift = 0.080
        self.target_clamp = 0.0
        self.cmd_inner_slide = self.INNER_SLIDE_HOME
        self.target_inner_slide = self.INNER_SLIDE_HOME
        self.cmd_inner_lift = self.INNER_LIFT_STOWED
        self.target_inner_lift = self.INNER_LIFT_STOWED
        self.cmd_fork_deploy = self.FORK_DEPLOY_STOWED
        self.target_fork_deploy = self.FORK_DEPLOY_STOWED
        self.cmd_camera_mast = self.CAM_MAST_STOWED
        self.target_camera_mast = self.CAM_MAST_STOWED

        # Jerk-limited S-curve WORLD-frame velocity state (prevents Coriolis lag while turning)
        self.cmd_wx = 0.0
        self.cmd_wy = 0.0
        self.cmd_wz = 0.0
        self.cmd_awx = 0.0
        self.cmd_awy = 0.0
        self.cmd_awz = 0.0
        self.mission_start_time: float | None = None

        # Coordination with Transporter Robot
        self.has_tr_pose = False
        self.tr_x = 0.0
        self.tr_y = -5.0
        self.on_l1 = False
        self.busy_in_transfer = False
        self.tr_clear_of_transfer = False
        self.available_stacks: list[dict] = []
        self.handled_stack_ids: set[int] = set()
        self.occupied_spots: set[tuple[float, float]] = set()
        self.spot_towers: dict[tuple[float, float], dict] = {}
        self.stacks_placed = 0
        self.sky_blocks_placed = 0
        self.on_l2 = False

        # Perception & grasp verification state
        self.detected_stack_marker: tuple[float, float, float] | None = None
        self.detected_tile_marker: tuple[float, float, float] | None = None
        self.pad_contacts: dict[str, tuple[float, set[str], float]] = {
            'left_lower': (-999.0, set(), 0.0),
            'right_lower': (-999.0, set(), 0.0),
            'left_upper': (-999.0, set(), 0.0),
            'right_upper': (-999.0, set(), 0.0),
        }
        self.verify_ok_since: float | None = None
        self.grasp_retries = 0
        self.max_grasp_retries = 3
        self.grasp_drop_warned = False
        self.grasp_lost_since: float | None = None

        # Mission queue
        self.team_sign = -1.0  # -1 Red, +1 Blue
        self.startup_planned = False
        self.waiting_for_stack = False
        self.mission_done = False
        self.steps: list[Step] = []
        self.step_idx = 0
        self.step_start_time: float | None = None
        self.settle_start_time: float | None = None
        self.climb_phase = 'approach'
        self.phase_enter_time: float | None = None
        self.last_watch_time = 0.0

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/builder/cmd_vel', 10)
        self.lift_pub = self.create_publisher(Float64, '/builder/fork_lift/cmd_pos', 10)
        self.clamp_pub = self.create_publisher(Float64, '/builder/fork_clamp/cmd_pos', 10)
        self.inner_mid_slide_pub = self.create_publisher(Float64, '/builder/inner_mid_slide/cmd_pos', 10)
        self.inner_slide_pub = self.create_publisher(Float64, '/builder/inner_slide/cmd_pos', 10)
        self.inner_lift_pub = self.create_publisher(Float64, '/builder/inner_lift/cmd_pos', 10)
        self.fork_deploy_pub = self.create_publisher(Float64, '/builder/fork_deploy/cmd_pos', 10)
        self.camera_mast_pub = self.create_publisher(Float64, '/builder/camera_mast/cmd_pos', 10)
        self.encoder_pub = self.create_publisher(Float64MultiArray, '/builder/wheel_encoders', 10)
        self.grasp_verified_pub = self.create_publisher(Bool, '/builder/grasp_verified', 10)

        self.on_l1_pub = self.create_publisher(Bool, '/coordination/builder_on_l1', 10)
        self.busy_pub = self.create_publisher(Bool, '/coordination/br_busy_in_transfer', 10)

        self.path_pub = self.create_publisher(Path, '/builder/path', 10)
        self.path_msg = Path()
        self.path_msg.header.frame_id = 'world'
        self.last_path_xy: tuple[float, float, float] | None = None

        marker_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.marker_pub = self.create_publisher(MarkerArray, '/arena_markers', marker_qos)

        # Subscribers
        self.create_subscription(Odometry, '/builder/robot_pose', self._pose_cb, 10)
        self.create_subscription(JointState, '/builder/joint_states', self._joint_cb, 10)
        self.create_subscription(Imu, '/builder/imu', self._imu_cb, 10)
        self.create_subscription(LaserScan, '/builder/scan', self._scan_cb, 10)
        self.create_subscription(LaserScan, '/builder/grip_lower', self._lower_grip_cb, 10)
        self.create_subscription(LaserScan, '/builder/grip_upper', self._upper_grip_cb, 10)
        self.create_subscription(Contacts, '/builder/contact/left_lower', lambda m: self._contact_cb('left_lower', m), 10)
        self.create_subscription(Contacts, '/builder/contact/right_lower', lambda m: self._contact_cb('right_lower', m), 10)
        self.create_subscription(Contacts, '/builder/contact/left_upper', lambda m: self._contact_cb('left_upper', m), 10)
        self.create_subscription(Contacts, '/builder/contact/right_upper', lambda m: self._contact_cb('right_upper', m), 10)
        self.create_subscription(Odometry, '/robot_pose', self._tr_pose_cb, 10)
        self.create_subscription(Image, '/builder/camera/image_raw', self._camera_cb, 5)
        self.create_subscription(String, '/coordination/transfer_ready', self._transfer_cb, 10)

        self.dt = 0.02  # 50 Hz S-curve holonomic control loop
        self.timer = self.create_timer(self.dt, self._control_loop)
        self.coord_timer = self.create_timer(0.15, self._publish_coordination)
        self.marker_timer = self.create_timer(1.5, self._publish_arena_markers)

        self.get_logger().info(
            f'AutoBuilder initialized (Mecanum + S-curve braking, speed_scale={self.speed_scale:.2f}x, '
            f'team={self.team_param}, target_stacks={self.num_stacks}). Waiting for /builder/robot_pose...'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _pose_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.x = float(p.x)
        self.y = float(p.y)
        self.z = float(p.z)
        self.roll, self.pitch, self.yaw = rpy_from_quaternion(q.x, q.y, q.z, q.w)
        self.has_pose = True

        # Record 3D trajectory for RViz2 Path display
        if self.last_path_xy is None or math.dist((self.x, self.y, self.z), self.last_path_xy) >= 0.08:
            ps = PoseStamped()
            ps.header.frame_id = 'world'
            ps.header.stamp = msg.header.stamp
            ps.pose = msg.pose.pose
            self.path_msg.header.stamp = msg.header.stamp
            self.path_msg.poses.append(ps)
            if len(self.path_msg.poses) > 1500:
                self.path_msg.poses = self.path_msg.poses[-1500:]
            self.path_pub.publish(self.path_msg)
            self.last_path_xy = (self.x, self.y, self.z)

    def _joint_cb(self, msg: JointState) -> None:
        vels = msg.velocity if len(msg.velocity) == len(msg.name) else [0.0] * len(msg.name)
        for name, pos, vel in zip(msg.name, msg.position, vels):
            if name == 'fork_lift_joint':
                self.actual_lift = float(pos)
                self.has_joints = True
            elif name == 'left_fork_joint':
                self.actual_left_clamp = float(pos)
            elif name == 'right_fork_joint':
                self.actual_right_clamp = float(pos)
            elif name == 'left_upper_fork_joint':
                self.actual_left_upper_clamp = float(pos)
            elif name == 'right_upper_fork_joint':
                self.actual_right_upper_clamp = float(pos)
            elif name == 'inner_mid_slide_joint':
                self.actual_inner_mid_slide = float(pos)
            elif name == 'inner_slide_joint':
                self.actual_inner_slide = float(pos)
            elif name == 'inner_lift_joint':
                self.actual_inner_lift = float(pos)
            elif name == 'fork_deploy_joint':
                self.actual_fork_deploy = float(pos)
            elif name == 'camera_mast_joint':
                self.actual_camera_mast = float(pos)
            elif name in ('fl_wheel_joint', 'fr_wheel_joint', 'rl_wheel_joint', 'rr_wheel_joint'):
                key = name[:2]
                self.wheel_rad[key] = float(pos)
                self.wheel_vel[key] = float(vel)

        # Publish 4WD quadrature wheel encoder telemetry: [fl,fr,rl,rr ticks, fl,fr,rl,rr m/s]
        rad_to_ticks = self.ENCODER_CPR / (2.0 * math.pi)
        enc = Float64MultiArray()
        enc.data = [
            float(round(self.wheel_rad['fl'] * rad_to_ticks)),
            float(round(self.wheel_rad['fr'] * rad_to_ticks)),
            float(round(self.wheel_rad['rl'] * rad_to_ticks)),
            float(round(self.wheel_rad['rr'] * rad_to_ticks)),
            float(self.wheel_vel['fl'] * self.WHEEL_RADIUS),
            float(self.wheel_vel['fr'] * self.WHEEL_RADIUS),
            float(self.wheel_vel['rl'] * self.WHEEL_RADIUS),
            float(self.wheel_vel['rr'] * self.WHEEL_RADIUS),
        ]
        self.encoder_pub.publish(enc)

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        _, pitch, _ = rpy_from_quaternion(q.x, q.y, q.z, q.w)
        self.imu_pitch = pitch
        self.has_imu = True

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.has_scan = True
        self.last_scan_time = self._now_sec()
        valid = []
        for i, r in enumerate(msg.ranges):
            ang = msg.angle_min + i * msg.angle_increment
            if abs(ang) <= 0.26 and math.isfinite(r) and msg.range_min < r < msg.range_max:
                valid.append(r)
        self.min_front_range = min(valid) if valid else msg.range_max

    def _lower_grip_cb(self, msg: LaserScan) -> None:
        self.has_lower_grip = True
        valid = [r for r in msg.ranges if math.isfinite(r) and msg.range_min < r < msg.range_max]
        self.lower_grip_range = min(valid) if valid else msg.range_max

    def _upper_grip_cb(self, msg: LaserScan) -> None:
        self.has_upper_grip = True
        valid = [r for r in msg.ranges if math.isfinite(r) and msg.range_min < r < msg.range_max]
        self.upper_grip_range = min(valid) if valid else msg.range_max

    def _contact_cb(self, pad: str, msg: Contacts) -> None:
        blocks: set[str] = set()
        max_force = 0.0
        for c in msg.contacts:
            for col_name in (c.collision1.name, c.collision2.name):
                if 'earth_block_' in col_name or 'sky_block_' in col_name:
                    blocks.add(col_name.split('::', 1)[0])
            for w in c.wrenches:
                f1 = math.sqrt(
                    w.body_1_wrench.force.x ** 2
                    + w.body_1_wrench.force.y ** 2
                    + w.body_1_wrench.force.z ** 2
                )
                f2 = math.sqrt(
                    w.body_2_wrench.force.x ** 2
                    + w.body_2_wrench.force.y ** 2
                    + w.body_2_wrench.force.z ** 2
                )
                max_force = max(max_force, f1, f2)
        if blocks:
            self.pad_contacts[pad] = (self._now_sec(), blocks, max_force)

    def _camera_cb(self, msg: Image) -> None:
        if msg.width == 0 or msg.height == 0 or len(msg.data) < msg.width * msg.height * 3:
            return
        self.img_width = int(msg.width)
        self.img_height = int(msg.height)
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        self.latest_image = arr.reshape((self.img_height, self.img_width, 3))
        self.has_camera = True

    def _tr_pose_cb(self, msg: Odometry) -> None:
        self.tr_x = float(msg.pose.pose.position.x)
        self.tr_y = float(msg.pose.pose.position.y)
        self.has_tr_pose = True

    def _transfer_cb(self, msg: String) -> None:
        try:
            data = json.loads(msg.data)
            self.available_stacks = list(data.get('delivered_stacks', []))
            self.tr_clear_of_transfer = bool(data.get('tr_clear_of_transfer', False))
        except Exception:
            pass

    def _publish_coordination(self) -> None:
        b1 = Bool()
        b1.data = self.on_l1
        self.on_l1_pub.publish(b1)

        b2 = Bool()
        b2.data = self.busy_in_transfer
        self.busy_pub.publish(b2)

    def _publish_cmd(self, vx: float, vy: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def _motion_limits(self, carrying: bool) -> tuple[float, float, float, float]:
        s = self.speed_scale
        if carrying:
            a_lin = 1.25 * (s ** 0.78)
            j_lin = 6.0 * (s ** 0.78)
            a_ang = 2.2 * min(s, 2.5)
            j_ang = 11.0 * min(s, 2.5)
        else:
            a_lin = 1.8 * s
            j_lin = 9.0 * s
            a_ang = 3.5 * min(s, 3.0)
            j_ang = 18.0 * min(s, 3.0)
        return a_lin, j_lin, a_ang, j_ang

    def _publish_smooth_cmd(
        self, wx_des: float, wy_des: float, wz_des: float, carrying: bool = False
    ) -> None:
        a_lin, j_lin, a_ang, j_ang = self._motion_limits(carrying)
        self.cmd_wx, self.cmd_awx = s_curve_axis(self.cmd_wx, self.cmd_awx, wx_des, a_lin, j_lin, self.dt)
        self.cmd_wy, self.cmd_awy = s_curve_axis(self.cmd_wy, self.cmd_awy, wy_des, a_lin, j_lin, self.dt)
        self.cmd_wz, self.cmd_awz = s_curve_axis(self.cmd_wz, self.cmd_awz, wz_des, a_ang, j_ang, self.dt)
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        vx_b = self.cmd_wx * cy + self.cmd_wy * sy
        vy_b = -self.cmd_wx * sy + self.cmd_wy * cy
        self._publish_cmd(vx_b, vy_b, self.cmd_wz)

    def _act_scale(self) -> float:
        return min(self.speed_scale, 2.5)

    def _publish_actuators(self) -> None:
        def slew(current: float, target: float, rate: float) -> float:
            step = rate * self.dt
            diff = target - current
            if abs(diff) <= step:
                return target
            return current + (step if diff > 0.0 else -step)

        act_s = self._act_scale()
        # Keep forks clear above motor mounts (>= 0.080 m) until fork_deploy is fully extended
        eff_target_lift = self.target_lift
        if self.actual_fork_deploy < -0.025 or self.cmd_fork_deploy < -0.025:
            eff_target_lift = max(eff_target_lift, 0.080)
        lift_rate = 0.50 if (eff_target_lift < self.cmd_lift) else min(0.68 * act_s, 0.88)
        self.cmd_lift = slew(self.cmd_lift, eff_target_lift, lift_rate)
        self.cmd_inner_slide = slew(self.cmd_inner_slide, self.target_inner_slide, 0.44 * act_s)
        self.cmd_inner_lift = slew(self.cmd_inner_lift, self.target_inner_lift, 0.46 * act_s)
        self.cmd_fork_deploy = slew(self.cmd_fork_deploy, self.target_fork_deploy, min(0.75 * act_s, 0.95))
        self.cmd_camera_mast = slew(self.cmd_camera_mast, self.target_camera_mast, min(0.95 * act_s, 1.20))

        m = Float64()
        m.data = float(self.cmd_lift)
        self.lift_pub.publish(m)

        c = Float64()
        c.data = float(self.target_clamp)
        self.clamp_pub.publish(c)

        # Split inner slide equally across the 2 zero-overlap telescopic stages
        stage_slide = 0.5 * float(self.cmd_inner_slide)
        msl = Float64()
        msl.data = stage_slide
        self.inner_mid_slide_pub.publish(msl)

        sl = Float64()
        sl.data = stage_slide
        self.inner_slide_pub.publish(sl)

        il = Float64()
        il.data = float(self.cmd_inner_lift)
        self.inner_lift_pub.publish(il)

        fd = Float64()
        fd.data = float(self.cmd_fork_deploy)
        self.fork_deploy_pub.publish(fd)

        cm = Float64()
        cm.data = float(self.cmd_camera_mast)
        self.camera_mast_pub.publish(cm)

    # ==================== PERCEPTION & GRASP VERIFICATION ====================

    def _detect_transfer_stack(
        self, nominal_x: float, nominal_y: float, half_width: float = 0.175
    ) -> tuple[float, float] | None:
        """Detect actual block/stack (x, y) in Transfer Area via 2D LiDAR to compensate TR offset."""
        if not self.has_scan or self.latest_scan is None:
            return None

        scan = self.latest_scan
        s = self.team_sign
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)
        roi_pts: list[tuple[float, float]] = []

        for i, r in enumerate(scan.ranges):
            if not (math.isfinite(r) and 0.25 < r < 3.0):
                continue
            ang = scan.angle_min + i * scan.angle_increment
            lx = self.LIDAR_X_LOCAL + r * math.cos(ang)
            ly = r * math.sin(ang)
            wx = self.x + lx * cy - ly * sy
            wy = self.y + lx * sy + ly * cy
            # Transfer Area ROI: x in [3.04, 3.96]*s, y in [-1.76, -0.84]
            if wx * s >= 3.04 and wx * s <= 3.96 and -1.76 <= wy <= -0.84:
                roi_pts.append((wx, wy))

        if len(roi_pts) < 5:
            return None

        # Isolate the front face closest to Level 1 (smallest |wx|)
        min_abs_x = min(abs(px) for px, _ in roi_pts)
        front_pts = [(px, py) for px, py in roi_pts if abs(px) <= min_abs_x + 0.08]
        if len(front_pts) < 4:
            return None

        xs = sorted(px for px, _ in front_pts)
        ys = sorted(py for _, py in front_pts)
        face_x = xs[len(xs) // 2]
        # Block center is half-width (0.175 m Earth / 0.100 m Sky) deeper into Transfer Area than the front face
        det_x = face_x + s * half_width
        det_y = 0.5 * (ys[0] + ys[-1])

        # Clamp within barrier-safe Transfer Area bounds (BR ±0.343 m wheel spheres clear [-1.80, -0.80] by >=17 mm)
        det_x = s * clamp(abs(det_x), 3.18, 3.82)
        det_y = clamp(det_y, -1.440, -1.160)

        # Reject gross outliers (> 0.28 m from nominal)
        if math.hypot(det_x - nominal_x, det_y - nominal_y) > 0.28:
            return None

        self.detected_stack_marker = (det_x, det_y, 0.96)
        return det_x, det_y

    def _active_pad_blocks(self, pad: str, now: float) -> set[str]:
        ts, blocks, _ = self.pad_contacts[pad]
        if (now - ts) <= self.CONTACT_MAX_AGE:
            return blocks
        return set()

    def _verify_dual_block_grasp(self, block_type: str = 'earth') -> tuple[bool, str]:
        """Prove target block(s) are physically pinched in BR's forks."""
        now = self._now_sec()
        if not (self.has_joints and self.has_lower_grip and self.has_upper_grip):
            return False, (
                f'sensors_missing(joints={self.has_joints}, '
                f'low_tof={self.has_lower_grip}, up_tof={self.has_upper_grip})'
            )

        ll = self._active_pad_blocks('left_lower', now)
        rl = self._active_pad_blocks('right_lower', now)
        low_avg = 0.5 * (self.actual_left_clamp + self.actual_right_clamp)
        low_diff = abs(self.actual_left_clamp - self.actual_right_clamp)

        if block_type == 'sky':
            sky_pinched = sorted(b for b in (ll & rl) if 'sky_block_' in b)
            # 200 mm Sky Block makes contact at ~0.136 m per fork on BR
            width_ok = (0.116 <= low_avg <= 0.156) and (low_diff <= 0.042)
            ok = bool(sky_pinched) and width_ok
            blk_str = sky_pinched[0] if sky_pinched else f'NONE(LL={sorted(ll)},RL={sorted(rl)})'
            detail = (
                f'sky=({blk_str}), '
                f'lower_tof={self.lower_grip_range:.3f}m, '
                f'forks=L({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})'
            )
            return ok, detail

        lu = self._active_pad_blocks('left_upper', now)
        ru = self._active_pad_blocks('right_upper', now)

        lower_pinched = sorted(ll & rl)
        upper_pinched = sorted(lu & ru)

        distinct_pair: tuple[str, str] | None = None
        for b_low in lower_pinched:
            for b_up in upper_pinched:
                if b_low != b_up:
                    distinct_pair = (b_low, b_up)
                    break
            if distinct_pair is not None:
                break

        up_avg = 0.5 * (self.actual_left_upper_clamp + self.actual_right_upper_clamp)
        up_diff = abs(self.actual_left_upper_clamp - self.actual_right_upper_clamp)
        # 350 mm block makes contact at ~0.060 m per fork (empty air closes to 0.150 m)
        width_ok = (
            (0.046 <= low_avg <= 0.086) and (low_diff <= 0.042)
            and (0.046 <= up_avg <= 0.086) and (up_diff <= 0.042)
        )
        lower_tof_ok = 0.005 <= self.lower_grip_range <= 0.16
        upper_tof_ok = 0.005 <= self.upper_grip_range <= 0.16

        ok = (distinct_pair is not None) and width_ok and lower_tof_ok and upper_tof_ok
        blk_str = f'{distinct_pair[0]} + {distinct_pair[1]}' if distinct_pair else (
            f'NONE(LL={sorted(ll)},RL={sorted(rl)},LU={sorted(lu)},RU={sorted(ru)})'
        )
        detail = (
            f'blocks=({blk_str}), '
            f'lower_tof={self.lower_grip_range:.3f}m({"OK" if lower_tof_ok else "MISS"}), '
            f'upper_tof={self.upper_grip_range:.3f}m({"OK" if upper_tof_ok else "MISS"}), '
            f'forks=L({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})/'
            f'U({self.actual_left_upper_clamp:.3f},{self.actual_right_upper_clamp:.3f})'
        )
        return ok, detail

    def _detect_green_building_tile(
        self, expected_x: float, expected_y: float, plane_z: float
    ) -> tuple[float, float] | None:
        """Segment the 500x500 mm green Building Spot tile in BR's front RGB camera and project to world."""
        if not self.has_camera or self.latest_image is None:
            return None

        img = self.latest_image
        r = img[:, :, 0].astype(np.int16)
        g = img[:, :, 1].astype(np.int16)
        b = img[:, :, 2].astype(np.int16)

        # Match spot_green = rgb(40, 100, 50) under Gazebo directional sun + ambient lighting
        green_mask = (g > 55) & ((g - r) > 20) & ((g - b) > 15) & (r < 140) & (b < 140)
        ys, xs = np.nonzero(green_mask)
        if xs.size < 10:
            return None

        u_med = float(np.median(xs))
        v_med = float(np.median(ys))

        # Keep pixels clustered near the dominant green blob (ignores distant other spots)
        inliers = (np.abs(xs - u_med) < 35) & (np.abs(ys - v_med) < 28)
        if int(np.count_nonzero(inliers)) < 8:
            return None

        u_c = float(np.mean(xs[inliers]))
        v_c = float(np.mean(ys[inliers]))

        # Pinhole camera projection -> ray in camera_link (X forward, Y left, Z up)
        fx = (self.img_width * 0.5) / math.tan(self.CAM_HFOV * 0.5)
        fy = fx
        cx = self.img_width * 0.5
        cy = self.img_height * 0.5

        ray_cam = np.array([1.0, -(u_c - cx) / fx, -(v_c - cy) / fy], dtype=np.float64)
        # Rotate camera pitch (+CAM_PITCH around Y pitches +X downward)
        cp = math.cos(self.CAM_PITCH)
        sp = math.sin(self.CAM_PITCH)
        r_cam_to_base = np.array([
            [cp, 0.0, sp],
            [0.0, 1.0, 0.0],
            [-sp, 0.0, cp],
        ], dtype=np.float64)
        ray_base = r_cam_to_base @ ray_cam

        r_base_to_world = rot_matrix_rpy(self.roll, self.pitch, self.yaw)
        ray_world = r_base_to_world @ ray_base
        if ray_world[2] >= -0.05:
            return None

        cam_origin_base = np.array([self.CAM_X_LOCAL, 0.0, self.CAM_Z_LOCAL], dtype=np.float64)
        cam_origin_world = np.array([self.x, self.y, self.z], dtype=np.float64) + r_base_to_world @ cam_origin_base

        t = (plane_z - cam_origin_world[2]) / ray_world[2]
        if t <= 0.15 or t > 4.5:
            return None

        tile_x = float(cam_origin_world[0] + t * ray_world[0])
        tile_y = float(cam_origin_world[1] + t * ray_world[1])

        # Sanity bound around expected Building Spot (500x500 mm tile)
        if math.hypot(tile_x - expected_x, tile_y - expected_y) > 0.30:
            return None

        # Clamp refinement within +/- 45 mm so the 350 mm block stays 100% inside the 500 mm green tile
        # even when the near edge of the tile is partially occluded by the carried 2-block stack
        refined_x = clamp(tile_x, expected_x - 0.045, expected_x + 0.045)
        refined_y = clamp(tile_y, expected_y - 0.045, expected_y + 0.045)
        self.detected_tile_marker = (refined_x, refined_y, plane_z + 0.03)
        return refined_x, refined_y

    def _publish_arena_markers(self) -> None:
        """Publish ABU Robocon 2027 arena geometry, Building Spots, and live sensor detections for RViz2."""
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        mid = 0

        def add_box(px, py, pz, sx, sy, sz, rgba, roll=0.0, ns='robocon_arena'):
            nonlocal mid
            mk = Marker()
            mk.header.frame_id = 'world'
            mk.header.stamp = stamp
            mk.ns = ns
            mk.id = mid
            mid += 1
            mk.type = Marker.CUBE
            mk.action = Marker.ADD
            mk.pose.position.x = float(px)
            mk.pose.position.y = float(py)
            mk.pose.position.z = float(pz)
            mk.pose.orientation.x = math.sin(roll / 2.0)
            mk.pose.orientation.w = math.cos(roll / 2.0)
            mk.scale.x = float(sx)
            mk.scale.y = float(sy)
            mk.scale.z = float(sz)
            mk.color.r, mk.color.g, mk.color.b, mk.color.a = rgba
            arr.markers.append(mk)

        # Ground halves
        add_box(-2.75, 0.0, -0.02, 5.5, 11.0, 0.04, (0.94, 0.82, 0.82, 0.45))
        add_box(2.75, 0.0, -0.02, 5.5, 11.0, 0.04, (0.67, 0.82, 0.90, 0.45))
        # Level 1 platform (z = 0.60)
        add_box(-1.50, 0.0, 0.30, 3.0, 6.0, 0.60, (0.92, 0.70, 0.63, 0.75))
        add_box(1.50, 0.0, 0.30, 3.0, 6.0, 0.60, (0.59, 0.84, 0.86, 0.75))
        # Transfer Areas (z = 0.60)
        add_box(-3.50, -1.30, 0.30, 1.0, 1.0, 0.60, (0.96, 0.67, 0.24, 0.85))
        add_box(3.50, -1.30, 0.30, 1.0, 1.0, 0.60, (0.24, 0.67, 0.96, 0.85))
        # Ramps
        theta = math.atan2(0.60, 3.50)
        hyp = math.hypot(3.50, 0.60)
        add_box(-3.50, 0.95, 0.285, 1.0, hyp, 0.03, (0.78, 0.59, 0.55, 0.85), roll=-theta)
        add_box(3.50, 0.95, 0.285, 1.0, hyp, 0.03, (0.51, 0.71, 0.78, 0.85), roll=-theta)
        # Level 2 platform (z = 0.90)
        add_box(0.0, 0.0, 0.75, 3.0, 3.0, 0.30, (0.75, 0.75, 0.73, 0.88))
        # L1 & L2 Green Building Spots (500 x 500 mm)
        for sx, sy, sz in [
            (-2.75, -2.75, 0.605), (-2.75, 2.75, 0.605),
            (2.75, -2.75, 0.605), (2.75, 2.75, 0.605),
            (0.0, -2.75, 0.605), (0.0, 2.75, 0.605),
            (-1.25, -1.25, 0.905), (-1.25, 1.25, 0.905),
            (1.25, -1.25, 0.905), (1.25, 1.25, 0.905),
        ]:
            add_box(sx, sy, sz, 0.50, 0.50, 0.01, (0.16, 0.55, 0.22, 0.95))

        # Live sensor detection overlays (detected stack in cyan, detected tile in bright lime)
        if self.detected_stack_marker is not None:
            dx, dy, dz = self.detected_stack_marker
            add_box(dx, dy, dz, 0.38, 0.38, 0.72, (0.05, 0.92, 0.95, 0.35), ns='detected_targets')
        if self.detected_tile_marker is not None:
            tx, ty, tz = self.detected_tile_marker
            add_box(tx, ty, tz, 0.52, 0.52, 0.04, (0.20, 1.00, 0.30, 0.55), ns='detected_targets')

        self.marker_pub.publish(arr)

    def _plan_startup_to_l1(self) -> None:
        if self.team_param == 'red':
            s = -1.0
        elif self.team_param == 'blue':
            s = 1.0
        else:
            s = -1.0 if self.x <= 0.0 else 1.0
        self.team_sign = s
        team_name = 'RED' if s < 0.0 else 'BLUE'
        ramp_yaw = -math.pi / 2.0
        face_transfer_yaw = math.pi if s < 0.0 else 0.0

        s_empty = self.speed_scale
        v_sprint = min(1.25 * s_empty, 4.2)
        v_corner = min(0.75 * min(s_empty, 2.0), 1.45)
        v_ramp = min(0.60 * s_empty, 1.50)

        # Wait briefly so TR pulls cleanly clear of the narrow [-5.50, -4.00] start corridor while deploying compact forks/mast
        startup_wait = max(self.start_delay, 1.6 / min(self.speed_scale, 2.5))
        self.mission_start_time = self._now_sec()
        self.steps = [
            Step(
                kind='forks',
                label=f'[BR {team_name}] Deploy compact forks/camera, raise for ramp clearance & let TR clear start zone',
                lift=self.LIFT_RAMP,
                clamp_pos=self.CLAMP_OPEN,
                deploy_startup=True,
                wait_sec=startup_wait,
            ),
            Step(
                kind='holo_move',
                label='[BR] Shift West into clear outer corridor south of stairs_red (x=-4.72, y=-3.20)',
                x0=self.x,
                y0=self.y,
                x=s * 4.72,
                y=-3.20,
                yaw=math.pi / 2.0,
                speed=v_sprint,
                corner_speed=v_sprint * 0.85,
                tol=0.14,
                match_yaw=True,
                stop_at_end=False,
            ),
            Step(
                kind='holo_move',
                label='[BR] Pass stairs_red safely with >0.37 m lateral clearance (x=-4.72, y=-1.20)',
                x0=s * 4.72,
                y0=-3.20,
                x=s * 4.72,
                y=-1.20,
                yaw=math.pi / 2.0,
                speed=v_sprint,
                corner_speed=v_sprint * 0.85,
                tol=0.16,
                match_yaw=True,
                stop_at_end=False,
            ),
            Step(
                kind='holo_move',
                label='[BR] Sprint North along corridor toward Ramp lane (holding heading)',
                x0=s * 4.72,
                y0=-1.20,
                x=s * 4.55,
                y=2.20,
                yaw=math.pi / 2.0,
                speed=v_sprint,
                corner_speed=v_sprint * 0.85,
                tol=0.16,
                match_yaw=True,
                stop_at_end=False,
            ),
            Step(
                kind='holo_move',
                label='[BR] Glide into open turnaround pocket clear of L1 NW corner',
                x0=s * 4.35,
                y0=2.20,
                x=s * 4.55,
                y=3.45,
                yaw=math.pi / 2.0 + 0.12 * s,
                speed=v_sprint,
                tol=0.10,
                yaw_tol=0.25,
                match_yaw=True,
                stop_at_end=True,
            ),
            Step(
                kind='holo_move',
                label='[BR] Rotate cleanly in open pocket to ramp_yaw',
                x0=s * 4.55,
                y0=3.45,
                x=s * 4.55,
                y=3.45,
                yaw=ramp_yaw,
                speed=v_sprint,
                tol=0.12,
                yaw_tol=0.06,
                match_yaw=True,
                stop_at_end=True,
            ),
            Step(
                kind='holo_move',
                label='[BR] Holonomic strafe onto Ramp center aligned with ramp_yaw',
                x0=s * 4.55,
                y0=3.45,
                x=s * 3.50,
                y=3.45,
                yaw=ramp_yaw,
                speed=v_sprint,
                tol=0.055,
                yaw_tol=0.035,
                match_yaw=True,
                stop_at_end=True,
            ),
            Step(
                kind='line',
                label='[BR] Climb Ramp onto Transfer Area (z=0.60 m)',
                x0=s * 3.50,
                y0=3.45,
                x=s * 3.50,
                y=-1.32,
                yaw=ramp_yaw,
                speed=v_ramp,
                tol=0.05,
                yaw_tol=0.05,
                match_yaw=True,
                stop_at_end=True,
                gentle_accel=True,
            ),
            Step(
                kind='holo_move',
                label='[BR] Holonomic strafe onto Level 1 & face Transfer Area (zero turn stop!)',
                x0=s * 3.50,
                y0=-1.32,
                x=s * 2.26,
                y=-1.38,
                yaw=face_transfer_yaw,
                speed=min(1.05 * s_empty, 2.6),
                tol=0.045,
                yaw_tol=0.025,
                match_yaw=True,
                stop_at_end=True,
            ),
            Step(
                kind='set_on_l1',
                label='[BR] Ready on Level 1 — signaling Transporter Robot',
                flag_value=True,
            ),
        ]
        self.step_idx = 0
        self.startup_planned = True
        self._start_current_step()

    def _select_building_spot(self, order: int, go_to_l2: bool, s: float) -> tuple[float, float]:
        """Return unoccupied Building Spot in confirmed order: L1 Shared Front -> L2 SE -> remaining."""
        if not go_to_l2:
            candidates = [
                (0.00, -2.66),        # Bottom-right of Red's legal L1 half (inside spot_l1_shared_front)
                (s * 2.68, -2.68),    # L1 Red/Blue Front
                (0.00, 2.66),         # L1 Shared Back
                (s * 2.68, 2.68),     # L1 Red/Blue Back
            ]
        else:
            candidates = [
                (-s * 1.25, -1.25),   # Bottom-right on Level 2 (spot_l2_se for Red: +1.25, -1.25)
                (-s * 1.25, 1.25),    # L2 NE for Red
                (s * 1.25, -1.25),    # L2 SW for Red
                (s * 1.25, 1.25),     # L2 NW for Red
            ]

        for cx, cy in candidates:
            key = (round(cx, 2), round(cy, 2))
            if key not in self.occupied_spots:
                return cx, cy
        raise RuntimeError(f'No free Building Spots remaining on {"L2" if go_to_l2 else "L1"}!')

    def _select_sky_target_tower(self) -> tuple[tuple[float, float], dict]:
        """Select a placed Earth Block tower without a Sky Block yet, preferring BR's current level."""
        candidates = [
            (key, tower)
            for key, tower in self.spot_towers.items()
            if tower['earth_count'] >= 1 and tower['sky_count'] == 0
        ]
        if not candidates:
            raise RuntimeError('No Earth Block tower available for Sky Block placement!')
        candidates.sort(key=lambda item: (item[1]['go_to_l2'] != self.on_l2, item[1]['go_to_l2']))
        return candidates[0]

    def _plan_stack_delivery(self, stack: dict) -> None:
        """Build holonomic sensor-guided pickup, grasp verify, and placement plan for Earth or Sky Blocks."""
        s = self.team_sign
        sid = int(stack['id'])
        btype = str(stack.get('type', 'earth'))
        is_sky = (btype == 'sky')
        clamp_cmd = self.CLAMP_SKY if is_sky else self.CLAMP_EARTH
        sx = float(stack['x'])
        sy = clamp(float(stack['y']), -1.440, -1.160)
        face_transfer_yaw = math.pi if s < 0.0 else 0.0
        engage_x = sx - s * self.GRIP_OFFSET
        wait_x = s * 2.26

        if not is_sky:
            order = self.stacks_placed
            go_to_l2 = (order % 2 == 1)
            spot_x, spot_y = self._select_building_spot(order, go_to_l2, s)
            spot_key = (round(spot_x, 2), round(spot_y, 2))
            self.occupied_spots.add(spot_key)
            self.spot_towers[spot_key] = {
                'x': spot_x,
                'y': spot_y,
                'go_to_l2': go_to_l2,
                'earth_count': 2,
                'sky_count': 0,
            }
            lift_approach = self.LIFT_CARRY
            lift_place = self.LIFT_PLACE
        else:
            spot_key, tower = self._select_sky_target_tower()
            spot_x = float(tower['x'])
            spot_y = float(tower['y'])
            go_to_l2 = bool(tower['go_to_l2']) and (not self.on_l2)
            stack_top_z = int(tower['earth_count']) * self.EARTH_BLOCK_HEIGHT
            lift_approach = stack_top_z + self.LIFT_SKY_PICKUP + self.SKY_CLEARANCE
            lift_place = stack_top_z + self.LIFT_SKY_PICKUP + self.LIFT_PLACE

        self.grasp_retries = 0
        self.grasp_drop_warned = False

        s_empty = self.speed_scale
        s_carry = self.speed_scale ** 0.80
        v_eng = min(0.45 * min(s_empty, 2.2), 0.95)
        v_carry = min(1.00 * s_carry, 2.6)
        v_corner = min(0.65 * min(s_carry, 2.0), 1.20)
        v_ret = min(1.15 * s_empty, 3.2)

        plan: list[Step] = []
        plan.append(Step(kind='set_busy', label=f'[BR Stack {sid}] Reserve Transfer Area', flag_value=True, block_type=btype))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Lower & open dual-tier forks wide (470 mm)',
            lift=self.LIFT_SKY_PICKUP if is_sky else self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_OPEN,
            wait_sec=0.10,
            block_type=btype,
        ))
        # Detect actual block/stack pose via LiDAR & compensate any TR placement error!
        plan.append(Step(
            kind='detect_transfer_stack',
            label=f'[BR Stack {sid}] LiDAR detect {"Sky Block" if is_sky else "stack"} & compensate TR offset',
            x=sx,
            y=sy,
            yaw=face_transfer_yaw,
            stack_id=sid,
            block_type=btype,
        ))
        plan.append(Step(
            kind='holo_move',
            label=f'[BR Stack {sid}] Holonomic strafe on L1 to detected {"Sky Block" if is_sky else "stack"} y={sy:.2f}',
            x0=self.x,
            y0=self.y,
            x=wait_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=min(1.05 * s_empty, 2.4),
            tol=0.025,
            yaw_tol=0.022,
            match_yaw=True,
            stop_at_end=True,
            block_type=btype,
        ))
        plan.append(Step(
            kind='line',
            label=f'[BR Stack {sid}] Drive into {"Sky Block" if is_sky else "stacked blocks"} at ({sx:.2f}, {sy:.2f})',
            x0=wait_x,
            y0=sy,
            x=engage_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=v_eng,
            tol=0.015,
            yaw_tol=0.022,
            match_yaw=True,
            stop_at_end=True,
            block_type=btype,
            use_tof_stop=True,
        ))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Clamp {"200 mm Sky Block" if is_sky else "both stacked Earth Blocks"}',
            lift=self.LIFT_SKY_PICKUP if is_sky else self.LIFT_FLOOR,
            clamp_pos=clamp_cmd,
            wait_sec=0.18,
            carrying=True,
            block_type=btype,
        ))
        plan.append(Step(
            kind='verify_dual_grasp',
            label=f'[BR Stack {sid}] Verify {"Sky Block" if is_sky else "BOTH blocks"} physically pinched (pre-lift)',
            x=sx,
            y=sy,
            yaw=face_transfer_yaw,
            carrying=True,
            stack_id=sid,
            go_to_l2=go_to_l2,
            spot_x=spot_x,
            spot_y=spot_y,
            block_type=btype,
        ))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Lift {"Sky Block" if is_sky else "stack"} to carry height ({self.LIFT_CARRY:.2f} m)',
            lift=self.LIFT_CARRY,
            clamp_pos=clamp_cmd,
            wait_sec=0.14,
            carrying=True,
            block_type=btype,
        ))
        plan.append(Step(
            kind='verify_dual_grasp',
            label=f'[BR Stack {sid}] Post-lift grasp check',
            x=sx,
            y=sy,
            yaw=face_transfer_yaw,
            carrying=True,
            stack_id=sid,
            go_to_l2=go_to_l2,
            spot_x=spot_x,
            spot_y=spot_y,
            block_type=btype,
        ))
        plan.append(Step(
            kind='line',
            label=f'[BR Stack {sid}] Back stack out of Transfer Area onto L1',
            x0=engage_x,
            y0=sy,
            x=wait_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=min(0.90 * s_carry, 2.0),
            corner_speed=v_corner,
            tol=0.06,
            yaw_tol=0.04,
            match_yaw=True,
            stop_at_end=False,
            reverse=True,
            carrying=True,
            block_type=btype,
        ))
        plan.append(Step(kind='set_busy', label=f'[BR Stack {sid}] Release Transfer Area for TR', flag_value=False, block_type=btype))

        if not go_to_l2 and not self.on_l2:
            # Place on Level 1 green Building Spot (default order 0 -> L1 Shared Front (0.00, -2.66))
            if abs(spot_x) < 0.25 and spot_y < -2.4:
                clear_x, clear_y = s * 2.05, -2.28
                stage_x, stage_y = s * 1.15, -2.28
            else:
                clear_x, clear_y = s * 2.10, spot_y * 0.72
                stage_x, stage_y = s * 1.98, -1.98 if spot_y < 0.0 else 1.98
            diag_yaw = math.atan2(spot_y - stage_y, spot_x - stage_x)
            place_x = spot_x - math.cos(diag_yaw) * self.GRIP_OFFSET
            place_y = spot_y - math.sin(diag_yaw) * self.GRIP_OFFSET

            plan.append(Step(
                kind='holo_move',
                label=f'[BR Stack {sid}] Holonomic glide south clear of L2 platform',
                x0=wait_x,
                y0=sy,
                x=clear_x,
                y=clear_y,
                yaw=diag_yaw,
                speed=v_carry,
                corner_speed=v_corner,
                tol=0.10,
                match_yaw=True,
                stop_at_end=False,
                carrying=True,
                block_type=btype,
            ))
            plan.append(Step(
                kind='holo_move',
                label=f'[BR Stack {sid}] Glide to L1 Building Spot staging ({stage_x:.2f}, {stage_y:.2f})',
                x0=clear_x,
                y0=clear_y,
                x=stage_x,
                y=stage_y,
                yaw=diag_yaw,
                speed=v_carry,
                tol=0.04,
                yaw_tol=0.022,
                match_yaw=True,
                stop_at_end=True,
                carrying=True,
                block_type=btype,
            ))
            if not is_sky:
                plan.append(Step(
                    kind='detect_building_tile',
                    label=f'[BR Stack {sid}] Camera detect L1 green Building Spot tile',
                    spot_x=spot_x,
                    spot_y=spot_y,
                    target_z=0.60,
                    carrying=True,
                    stack_id=sid,
                    block_type=btype,
                ))
            else:
                plan.append(Step(
                    kind='forks',
                    label=f'[BR Stack {sid}] Raise Sky Block clear above L1 Earth tower ({lift_approach:.2f} m)',
                    lift=lift_approach,
                    clamp_pos=clamp_cmd,
                    wait_sec=0.22,
                    carrying=True,
                    block_type=btype,
                ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Position {"Sky Block" if is_sky else "stack"} onto L1 Building Spot',
                x0=stage_x,
                y0=stage_y,
                x=place_x,
                y=place_y,
                yaw=diag_yaw,
                speed=min((0.48 if is_sky else 0.62) * min(s_carry, 2.0), 1.20),
                tol=0.015,
                yaw_tol=0.022,
                match_yaw=True,
                stop_at_end=True,
                carrying=True,
                block_type=btype,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Lower {"Sky Block" if is_sky else "stack"} onto L1 {"Earth tower" if is_sky else "Building Spot"} (lift={lift_place:.3f} m)',
                lift=lift_place,
                clamp_pos=clamp_cmd,
                wait_sec=0.18 if is_sky else 0.16,
                carrying=True,
                block_type=btype,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Release forks on L1 Building Spot',
                lift=lift_place,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.30 if is_sky else 0.12,
                block_type=btype,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Back clear of placed L1 {"Sky Block" if is_sky else "tower foundation"}',
                x0=place_x,
                y0=place_y,
                x=stage_x,
                y=stage_y,
                yaw=diag_yaw,
                speed=min(0.90 * s_empty, 2.2),
                corner_speed=min(0.70 * min(s_empty, 2.0), 1.4),
                tol=0.08,
                match_yaw=True,
                stop_at_end=is_sky,
                reverse=True,
                block_type=btype,
            ))
            if is_sky:
                plan.append(Step(
                    kind='forks',
                    label=f'[BR Stack {sid}] Lower forks after clearing L1 tower',
                    lift=self.LIFT_FLOOR,
                    clamp_pos=self.CLAMP_OPEN,
                    wait_sec=0.12,
                    block_type=btype,
                ))
            plan.append(Step(
                kind='holo_move',
                label=f'[BR Stack {sid}] Holonomic return to L1 waiting spot beside Transfer Area',
                x0=stage_x,
                y0=stage_y,
                x=wait_x,
                y=-1.38,
                yaw=face_transfer_yaw,
                speed=v_ret,
                tol=0.05,
                yaw_tol=0.025,
                match_yaw=True,
                stop_at_end=True,
                block_type=btype,
            ))
        else:
            # Climb 300 mm step onto Level 2 (z = 0.90 m) & place on spot (order 1 -> L2 SE (+1.25, -1.25))
            climb_y = -0.72 if spot_y < 0.0 else 0.72
            climb_yaw = 0.0 if s < 0.0 else math.pi
            l2_wall_x = s * 1.50
            l2_stage_x = s * 2.26
            l2_approach_x = -s * 0.35
            l2_approach_y = -0.82 if spot_y < 0.0 else 0.82

            diag_yaw = math.atan2(spot_y - l2_approach_y, spot_x - l2_approach_x)
            place_x = spot_x - math.cos(diag_yaw) * self.GRIP_OFFSET
            place_y = spot_y - math.sin(diag_yaw) * self.GRIP_OFFSET

            if go_to_l2:
                plan.append(Step(
                    kind='holo_move',
                    label=f'[BR Stack {sid}] Holonomic glide to L2 climb lane ({l2_stage_x:.2f}, {climb_y:.2f})',
                    x0=wait_x,
                    y0=sy,
                    x=l2_stage_x,
                    y=climb_y,
                    yaw=climb_yaw,
                    speed=v_carry,
                    tol=0.035,
                    yaw_tol=0.022,
                    match_yaw=True,
                    stop_at_end=True,
                    carrying=True,
                    block_type=btype,
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[BR Stack {sid}] Raise {"Sky Block" if is_sky else "stack"} clear of 300 mm L2 wall ({self.LIFT_CLIMB_L2:.2f} m)',
                    lift=self.LIFT_CLIMB_L2,
                    clamp_pos=clamp_cmd,
                    wait_sec=0.22,
                    carrying=True,
                    block_type=btype,
                ))
                plan.append(Step(
                    kind='climb_step',
                    label=f'[BR Stack {sid}] Zero-overlap Dual-Chassis climb onto Level 2 (z=0.90 m)',
                    x=s * 1.25,
                    y=climb_y,
                    yaw=climb_yaw,
                    wall_x=l2_wall_x,
                    target_z=0.90,
                    carrying=True,
                    block_type=btype,
                ))
            plan.append(Step(
                kind='holo_move',
                label=f'[BR Stack {sid}] Holonomic glide across L2 to ({l2_approach_x:.2f}, {l2_approach_y:.2f})',
                x0=s * 1.25,
                y0=climb_y,
                x=l2_approach_x,
                y=l2_approach_y,
                yaw=diag_yaw,
                speed=v_carry,
                tol=0.04,
                yaw_tol=0.022,
                match_yaw=True,
                stop_at_end=True,
                carrying=True,
                block_type=btype,
            ))
            if not is_sky:
                plan.append(Step(
                    kind='detect_building_tile',
                    label=f'[BR Stack {sid}] Camera detect L2 green Building Spot tile',
                    spot_x=spot_x,
                    spot_y=spot_y,
                    target_z=0.90,
                    carrying=True,
                    stack_id=sid,
                    block_type=btype,
                ))
            else:
                plan.append(Step(
                    kind='forks',
                    label=f'[BR Stack {sid}] Raise Sky Block clear above L2 Earth tower ({lift_approach:.2f} m)',
                    lift=lift_approach,
                    clamp_pos=clamp_cmd,
                    wait_sec=0.22,
                    carrying=True,
                    block_type=btype,
                ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Position {"Sky Block" if is_sky else "stack"} onto L2 Building Spot',
                x0=l2_approach_x,
                y0=l2_approach_y,
                x=place_x,
                y=place_y,
                yaw=diag_yaw,
                speed=min((0.48 if is_sky else 0.60) * min(s_carry, 2.0), 1.15),
                tol=0.015,
                yaw_tol=0.022,
                match_yaw=True,
                stop_at_end=True,
                carrying=True,
                block_type=btype,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Lower {"Sky Block" if is_sky else "stack"} onto L2 {"Earth tower" if is_sky else "Building Spot"} (lift={lift_place:.3f} m)',
                lift=lift_place,
                clamp_pos=clamp_cmd,
                wait_sec=0.18 if is_sky else 0.16,
                carrying=True,
                block_type=btype,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Release forks on L2 Building Spot',
                lift=lift_place,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.30 if is_sky else 0.12,
                block_type=btype,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Back clear of placed Level 2 {"Sky Block" if is_sky else "stack"}',
                x0=place_x,
                y0=place_y,
                x=place_x - math.cos(diag_yaw) * 0.36,
                y=place_y - math.sin(diag_yaw) * 0.36,
                yaw=diag_yaw,
                speed=min(0.85 * s_empty, 2.0),
                tol=0.04,
                stop_at_end=True,
                reverse=True,
                block_type=btype,
            ))
            if is_sky:
                plan.append(Step(
                    kind='forks',
                    label=f'[BR Stack {sid}] Lower forks after clearing L2 tower',
                    lift=self.LIFT_FLOOR,
                    clamp_pos=self.CLAMP_OPEN,
                    wait_sec=0.12,
                    block_type=btype,
                ))

        plan.append(Step(
            kind='mark_placed',
            label=f'[BR Stack {sid}] {"Sky Block" if is_sky else "Stack"} {sid} placed on Building Spot!',
            spot_x=spot_x,
            spot_y=spot_y,
            block_type=btype,
        ))

        self.steps = plan
        self.step_idx = 0
        self.waiting_for_stack = False
        self.handled_stack_ids.add(sid)
        self._start_current_step()

    def _insert_grasp_retry(self, failed_step: Step) -> None:
        """Back out, re-scan Transfer Area target with LiDAR, and re-attempt grasp."""
        s = self.team_sign
        sid = failed_step.stack_id
        btype = failed_step.block_type
        is_sky = (btype == 'sky')
        clamp_cmd = self.CLAMP_SKY if is_sky else self.CLAMP_EARTH
        pickup_lift = self.LIFT_SKY_PICKUP if is_sky else self.LIFT_FLOOR
        wait_x = s * 2.26
        face_transfer_yaw = failed_step.yaw
        v_eng = min(0.42 * min(self.speed_scale, 2.0), 0.85)

        retry_steps = [
            Step(
                kind='forks',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Open & lower forks to reset',
                lift=pickup_lift,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
                block_type=btype,
            ),
            Step(
                kind='line',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Back out to re-scan stack',
                x0=failed_step.x - s * self.GRIP_OFFSET,
                y0=failed_step.y,
                x=wait_x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                speed=0.80,
                tol=0.04,
                yaw_tol=0.03,
                match_yaw=True,
                stop_at_end=True,
                reverse=True,
                block_type=btype,
            ),
            Step(
                kind='detect_transfer_stack',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-scan {"Sky Block" if is_sky else "stack"} with LiDAR',
                x=failed_step.x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='holo_move',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-align on L1 with {"Sky Block" if is_sky else "stack"}',
                x0=wait_x,
                y0=failed_step.y,
                x=wait_x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                speed=1.00,
                tol=0.025,
                yaw_tol=0.020,
                match_yaw=True,
                stop_at_end=True,
                block_type=btype,
            ),
            Step(
                kind='line',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-engage {"Sky Block" if is_sky else "stacked blocks"}',
                x0=wait_x,
                y0=failed_step.y,
                x=failed_step.x - s * self.GRIP_OFFSET,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                speed=v_eng,
                tol=0.014,
                yaw_tol=0.020,
                match_yaw=True,
                stop_at_end=True,
                block_type=btype,
                use_tof_stop=True,
            ),
            Step(
                kind='forks',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-clamp {"Sky Block" if is_sky else "both stacked blocks"}',
                lift=pickup_lift,
                clamp_pos=clamp_cmd,
                wait_sec=0.22,
                carrying=True,
                block_type=btype,
            ),
            Step(
                kind='verify_dual_grasp',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Verify grasp (pre-lift)',
                x=failed_step.x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                carrying=True,
                stack_id=sid,
                go_to_l2=failed_step.go_to_l2,
                spot_x=failed_step.spot_x,
                spot_y=failed_step.spot_y,
                block_type=btype,
            ),
            Step(
                kind='forks',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Lift to carry height ({self.LIFT_CARRY:.2f} m)',
                lift=self.LIFT_CARRY,
                clamp_pos=clamp_cmd,
                wait_sec=0.15,
                carrying=True,
                block_type=btype,
            ),
            Step(
                kind='verify_dual_grasp',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-verify post-lift grasp',
                x=failed_step.x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                carrying=True,
                stack_id=sid,
                go_to_l2=failed_step.go_to_l2,
                spot_x=failed_step.spot_x,
                spot_y=failed_step.spot_y,
                block_type=btype,
            ),
        ]
        tail_idx = self.step_idx + 1
        while tail_idx < len(self.steps) and self.steps[tail_idx].kind in ('forks', 'verify_dual_grasp'):
            tail_idx += 1
        self.steps = self.steps[:self.step_idx] + retry_steps + self.steps[tail_idx:]
        self._start_current_step()

    def _abort_br_stack(self, failed_step: Step) -> None:
        """Open & lower forks, back out of Transfer Area, and wait cleanly for next stack."""
        s = self.team_sign
        sid = failed_step.stack_id
        wait_x = s * 2.26
        face_transfer_yaw = failed_step.yaw
        self.occupied_spots.discard((round(failed_step.spot_x, 2), round(failed_step.spot_y, 2)))

        self.steps = [
            Step(
                kind='forks',
                label=f'[BR Stack {sid} ABORT] Open & lower forks after unverified grasp',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
            ),
            Step(
                kind='line',
                label=f'[BR Stack {sid} ABORT] Back clear of Transfer Area onto L1',
                x0=failed_step.x - s * self.GRIP_OFFSET,
                y0=failed_step.y,
                x=wait_x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                speed=0.90,
                tol=0.05,
                stop_at_end=True,
                reverse=True,
            ),
            Step(kind='set_busy', label=f'[BR Stack {sid} ABORT] Release Transfer Area for TR', flag_value=False),
            Step(
                kind='holo_move',
                label=f'[BR Stack {sid} ABORT] Holonomic return to L1 waiting spot',
                x0=wait_x,
                y0=failed_step.y,
                x=wait_x,
                y=-1.38,
                yaw=face_transfer_yaw,
                speed=1.35,
                tol=0.06,
                match_yaw=True,
                stop_at_end=True,
            ),
        ]
        self.step_idx = 0
        self._start_current_step()

    def _start_current_step(self) -> None:
        if self.step_idx >= len(self.steps):
            self.cmd_wx = self.cmd_wy = self.cmd_wz = 0.0
            self.cmd_awx = self.cmd_awy = self.cmd_awz = 0.0
            self._publish_cmd(0.0, 0.0, 0.0)
            if self.stacks_placed >= self.num_stacks and self.sky_blocks_placed >= self.num_sky_blocks:
                self.mission_done = True
                elapsed_tot = self._now_sec() - (self.mission_start_time or self._now_sec())
                self.get_logger().info(
                    f'BUILDER MISSION COMPLETE! Placed {self.stacks_placed} Earth stacks '
                    f'({self.stacks_placed * 2} Earth Blocks) and {self.sky_blocks_placed} Sky Block(s) '
                    f'in {elapsed_tot:.1f}s sim-time [speed_scale={self.speed_scale:.2f}x] onto L1 & L2 Building Spots.'
                )
            else:
                self.waiting_for_stack = True
                self.get_logger().info(
                    f'[BR] Waiting on Level 1 for Transporter Robot to place stack '
                    f'{self.stacks_placed + 1}/{self.num_stacks} in Transfer Area...'
                )
            return

        step = self.steps[self.step_idx]
        self.step_start_time = self._now_sec()
        self.settle_start_time = None
        self.verify_ok_since = None
        self.grasp_lost_since = None
        if step.kind == 'forks':
            self.target_lift = step.lift
            self.target_clamp = step.clamp_pos
            if step.deploy_startup:
                self.target_fork_deploy = self.FORK_DEPLOY_OUT
                self.target_camera_mast = self.CAM_MAST_DEPLOYED
        elif step.kind == 'climb_step':
            # Stow telescopic camera mast before L2 climb so Rule 11.7 <= 1200 mm height holds throughout climb
            self.target_camera_mast = self.CAM_MAST_STOWED
            self.climb_phase = 'approach'
            self.phase_enter_time = self.step_start_time
        self.get_logger().info(
            f'BR Step {self.step_idx + 1}/{len(self.steps)}: {step.label} '
            f'[pos=({self.x:+.2f},{self.y:+.2f},{self.z:+.2f}) yaw={math.degrees(self.yaw):+.0f}]'
        )

    def _advance(self) -> None:
        self.step_idx += 1
        self._start_current_step()

    def _next_ready_stack(self) -> dict | None:
        if not self.tr_clear_of_transfer:
            return None
        pending = [st for st in self.available_stacks if int(st['id']) not in self.handled_stack_ids]
        if not pending:
            return None
        pending.sort(key=lambda st: abs(float(st['x'])))
        return pending[0]

    def _control_loop(self) -> None:
        self._publish_actuators()

        if not self.has_pose:
            self._publish_cmd(0.0, 0.0, 0.0)
            return

        if not self.sensors_logged and self.has_imu and self.has_scan:
            self.sensors_logged = True
            self.get_logger().info(
                f'[BR Sensors Online] LiDAR front={self.min_front_range:.2f}m, '
                f'IMU pitch={math.degrees(self.imu_pitch):+.1f} deg, '
                f'Camera={"OK" if self.has_camera else "WAIT"}, '
                f'DualToF=({self.lower_grip_range:.2f},{self.upper_grip_range:.2f})m'
            )

        active_btype = self.steps[self.step_idx].block_type if (self.steps and self.step_idx < len(self.steps)) else 'earth'
        grasp_ok_now, grasp_info_now = self._verify_dual_block_grasp(active_btype)
        gv_msg = Bool()
        gv_msg.data = grasp_ok_now
        self.grasp_verified_pub.publish(gv_msg)

        if not self.startup_planned:
            self._plan_startup_to_l1()
            return

        if self.mission_done:
            self._publish_cmd(0.0, 0.0, 0.0)
            return

        if self.waiting_for_stack:
            self._publish_smooth_cmd(0.0, 0.0, 0.0, False)
            nxt = self._next_ready_stack()
            if nxt is not None:
                self._plan_stack_delivery(nxt)
            return

        step = self.steps[self.step_idx]
        now = self._now_sec()
        elapsed = now - (self.step_start_time or now)

        # Continuous in-transit grasp integrity monitor while carrying (real 4-pad + ToF + width)
        if step.carrying and step.kind in ('holo_move', 'line', 'climb_step') and not self.grasp_drop_warned:
            if not grasp_ok_now:
                if self.grasp_lost_since is None:
                    self.grasp_lost_since = now
                elif (now - self.grasp_lost_since) >= 0.15:
                    self.grasp_drop_warned = True
                    self.get_logger().warn(
                        f'[BR Grasp Monitor] LOST 2-BLOCK CONTACT during "{step.label}": {grasp_info_now}'
                    )
            else:
                self.grasp_lost_since = None

        if step.kind == 'set_on_l1':
            self.on_l1 = step.flag_value
            self._publish_coordination()
            self._advance()
            return

        if step.kind == 'set_busy':
            self.busy_in_transfer = step.flag_value
            self._publish_coordination()
            self._advance()
            return

        if step.kind == 'mark_placed':
            if step.block_type == 'sky':
                self.sky_blocks_placed += 1
                key = (round(step.spot_x, 2), round(step.spot_y, 2))
                if key in self.spot_towers:
                    self.spot_towers[key]['sky_count'] += 1
            else:
                self.stacks_placed += 1
            self._advance()
            return

        if step.kind == 'detect_transfer_stack':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, False)
            if self.last_scan_time <= (self.step_start_time or now) and elapsed < 0.35:
                return
            half_w = 0.100 if step.block_type == 'sky' else 0.175
            det = self._detect_transfer_stack(step.x, step.y, half_width=half_w)
            if det is not None:
                det_x, det_y = det
                dx_mm = (det_x - step.x) * 1000.0
                dy_mm = (det_y - step.y) * 1000.0
                self.get_logger().info(
                    f'[BR LiDAR Stack Detect] Stack {step.stack_id} detected at ({det_x:.3f}, {det_y:.3f}) '
                    f'vs TR report ({step.x:.3f}, {step.y:.3f}) -> compensating ({dx_mm:+.1f}, {dy_mm:+.1f}) mm'
                )
                # Update downstream align, engage, backout, and verify steps in the current pickup sequence
                engage_x = det_x - self.team_sign * self.GRIP_OFFSET
                for k in range(self.step_idx + 1, min(len(self.steps), self.step_idx + 10)):
                    s_k = self.steps[k]
                    if s_k.kind == 'holo_move' and ('strafe on L1' in s_k.label or 'Re-align on L1' in s_k.label):
                        s_k.y = det_y
                    elif s_k.kind == 'line' and not s_k.reverse and s_k.use_tof_stop:
                        s_k.x = engage_x
                        s_k.y0 = det_y
                        s_k.y = det_y
                    elif s_k.kind == 'line' and s_k.reverse and 'Back stack out' in s_k.label:
                        s_k.x0 = engage_x
                        s_k.y0 = det_y
                        s_k.y = det_y
                    elif s_k.kind == 'verify_dual_grasp':
                        s_k.x = det_x
                        s_k.y = det_y
                    elif s_k.kind == 'set_busy' and not s_k.flag_value:
                        for j in range(k + 1, min(len(self.steps), k + 4)):
                            if self.steps[j].kind == 'holo_move':
                                self.steps[j].y0 = det_y
                                break
                        break
            else:
                self.get_logger().info(
                    f'[BR LiDAR Stack Detect] Using TR-reported stack pose ({step.x:.3f}, {step.y:.3f})'
                )
            self._advance()
            return

        if step.kind == 'verify_dual_grasp':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
            if grasp_ok_now:
                if self.verify_ok_since is None:
                    self.verify_ok_since = now
                if (now - self.verify_ok_since) >= self.VERIFY_DWELL_SEC:
                    self.get_logger().info(
                        f'[BR Grasp Verify] Stack {step.stack_id}: '
                        f'{"SKY BLOCK" if step.block_type == "sky" else "BOTH BLOCKS"} PROPERLY GRABBED ({grasp_info_now})'
                    )
                    self._advance()
                return

            self.verify_ok_since = None
            if elapsed < self.VERIFY_TIMEOUT_SEC:
                return

            if self.grasp_retries < self.max_grasp_retries:
                self.grasp_retries += 1
                self.get_logger().warn(
                    f'[BR Grasp Verify] Stack {step.stack_id}: GRASP INCOMPLETE ({grasp_info_now}) '
                    f'-> executing retry {self.grasp_retries}/{self.max_grasp_retries}'
                )
                self._insert_grasp_retry(step)
                return

            self.get_logger().error(
                f'[BR Grasp Verify] Stack {step.stack_id}: FAILED: could not verify 2 distinct blocks '
                f'after {self.max_grasp_retries} retries ({grasp_info_now})'
            )
            self._abort_br_stack(step)
            return

        if step.kind == 'detect_building_tile':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
            det = self._detect_green_building_tile(step.spot_x, step.spot_y, step.target_z)
            if det is not None and self.step_idx + 1 < len(self.steps):
                tile_x, tile_y = det
                # Keep L1 Shared Front south clearance safe against l1_barrier_front (y=-2.96)
                if abs(step.spot_x) < 0.15 and step.spot_y < -2.4:
                    tile_y = clamp(tile_y, -2.68, -2.60)
                err_mm = math.hypot(tile_x - step.spot_x, tile_y - step.spot_y) * 1000.0
                nxt = self.steps[self.step_idx + 1]
                if nxt.kind == 'line':
                    new_yaw = math.atan2(tile_y - self.y, tile_x - self.x)
                    nxt.yaw = new_yaw
                    nxt.x = tile_x - math.cos(new_yaw) * self.GRIP_OFFSET
                    nxt.y = tile_y - math.sin(new_yaw) * self.GRIP_OFFSET
                    spot_key = (round(step.spot_x, 2), round(step.spot_y, 2))
                    if spot_key in self.spot_towers:
                        self.spot_towers[spot_key]['x'] = tile_x
                        self.spot_towers[spot_key]['y'] = tile_y
                    self.get_logger().info(
                        f'[BR Vision Tile Detect] Green Building Spot detected at ({tile_x:.3f}, {tile_y:.3f}) '
                        f'[nominal=({step.spot_x:.2f}, {step.spot_y:.2f}), delta={err_mm:.1f} mm] '
                        f'-> refined place=({nxt.x:.3f}, {nxt.y:.3f})'
                    )
            else:
                self.get_logger().info(
                    f'[BR Vision Tile Detect] Spot ({step.spot_x:.2f}, {step.spot_y:.2f}) occluded/not in FOV -> using calibrated spot'
                )
            self._advance()
            return

        if step.kind == 'forks':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
            touchdown = (
                ('Lower' in step.label)
                and step.carrying
                and self.has_joints
                and (self.actual_lift <= 0.080)
                and (abs(self.pitch) >= 0.025)
            )
            if touchdown:
                self.target_lift = self.actual_lift
                self.cmd_lift = self.actual_lift
                if self.step_idx + 1 < len(self.steps) and 'Release forks' in self.steps[self.step_idx + 1].label:
                    self.steps[self.step_idx + 1].lift = max(self.steps[self.step_idx + 1].lift, self.actual_lift)
                self._advance()
                return
            lift_ok = (not self.has_joints) or (abs(self.actual_lift - step.lift) <= 0.022)
            cmd_ok = abs(self.cmd_lift - step.lift) <= 0.002
            deploy_ok = True
            if step.deploy_startup and self.has_joints:
                deploy_ok = (
                    abs(self.actual_fork_deploy - self.FORK_DEPLOY_OUT) <= 0.015
                    and abs(self.actual_camera_mast - self.CAM_MAST_DEPLOYED) <= 0.025
                )
            if elapsed >= step.wait_sec and ((lift_ok and cmd_ok and deploy_ok) or elapsed >= step.wait_sec + 1.2):
                self._advance()
            return

        if step.kind in ('holo_move', 'line'):
            # Pre-intersection single-priority yield: BR waits south of NW corner until TR enters North lane (|tr_x| <= 3.15)
            if (
                step.kind == 'holo_move'
                and not self.on_l1
                and (1.10 <= self.y <= 2.90)
                and self.has_tr_pose
                and self.tr_y > 0.80
                and abs(self.tr_x) > 3.15
            ):
                self._publish_smooth_cmd(0.0, 0.0, 0.0, False)
                return
            ex = step.x - self.x
            ey = step.y - self.y
            dist = math.hypot(ex, ey)

            seg_dx = step.x - step.x0
            seg_dy = step.y - step.y0
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len > 0.05:
                tx, ty = seg_dx / seg_len, seg_dy / seg_len
                lx, ly = -ty, tx
                cte = ex * lx + ey * ly
                along_rem = ex * tx + ey * ty
            else:
                tx = ex / dist if dist > 1e-6 else 1.0
                ty = ey / dist if dist > 1e-6 else 0.0
                lx, ly = -ty, tx
                cte = 0.0
                along_rem = dist

            yaw_err = wrap_angle(step.yaw - self.yaw) if step.match_yaw else 0.0
            if elapsed >= 10.0 and now - self.last_watch_time >= 4.0:
                self.last_watch_time = now
                self.get_logger().info(
                    f'[BR StepWatch] "{step.label}" t={elapsed:.1f}s pos=({self.x:+.3f},{self.y:+.3f}) '
                    f'yaw={math.degrees(self.yaw):+.1f} goal=({step.x:+.3f},{step.y:+.3f}) dist={dist:.3f} '
                    f'forks=({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})'
                )

            tof_thresh = 0.108 if step.block_type == 'sky' else 0.034
            tof_done = (
                step.kind == 'line'
                and not step.reverse
                and not step.carrying
                and step.use_tof_stop
                and self.has_lower_grip
                and self.lower_grip_range <= tof_thresh
                and dist <= 0.14
            )
            if step.stop_at_end:
                pos_done = dist <= step.tol
                ready_to_advance = pos_done and (not step.match_yaw or abs(yaw_err) <= step.yaw_tol)
            else:
                pos_done = (dist <= step.tol) or (seg_len > 0.05 and along_rem <= step.tol and abs(cte) <= max(0.24, step.tol * 1.5))
                ready_to_advance = (pos_done and (not step.match_yaw or abs(yaw_err) <= max(step.yaw_tol, 0.25))) or (seg_len > 0.05 and along_rem <= 0.0 and abs(cte) < 0.45)

            use_gentle = step.carrying or step.gentle_accel

            if ready_to_advance or tof_done:
                if not step.stop_at_end:
                    self._advance()
                    return
                self._publish_smooth_cmd(0.0, 0.0, 0.0, use_gentle)
                if math.hypot(self.cmd_wx, self.cmd_wy) <= 0.07 or (elapsed > 0.20 and abs(self.cmd_wx) + abs(self.cmd_wy) < 0.14):
                    if self.settle_start_time is None:
                        self.settle_start_time = now
                    elif now - self.settle_start_time >= 0.02:
                        self._advance()
                return

            self.settle_start_time = None
            a_lin, j_lin, a_ang, _ = self._motion_limits(use_gentle)
            tau_j = min(0.18, 0.5 * a_lin / max(j_lin, 1e-6))
            a_dec = 0.62 * a_lin

            if step.stop_at_end:
                d_eff = max(0.0, dist - step.tol * 0.25)
                v_brake = math.sqrt((a_dec * tau_j) ** 2 + 2.0 * a_dec * d_eff) - a_dec * tau_j
                if dist > step.tol:
                    v_mag = min(step.speed, v_brake, max(0.045 if dist < 0.08 else 0.09, 2.5 * dist))
                else:
                    v_mag = 0.0
            else:
                v_brake = math.sqrt((step.corner_speed ** 2) + 2.0 * a_dec * max(0.0, dist))
                v_mag = min(step.speed, v_brake)

            if dist > 1e-4 and v_mag > 0.0:
                if seg_len > 0.05 and dist > 0.16 and not (pos_done and not step.stop_at_end):
                    v_cte = clamp(2.4 * cte, -(0.45 * v_mag + 0.12), 0.45 * v_mag + 0.12)
                    ux, uy = ex / dist, ey / dist
                    wx_des = v_mag * (0.70 * ux + 0.30 * tx) + v_cte * lx
                    wy_des = v_mag * (0.70 * uy + 0.30 * ty) + v_cte * ly
                else:
                    wx_des = v_mag * (ex / dist)
                    wy_des = v_mag * (ey / dist)
            else:
                wx_des, wy_des = 0.0, 0.0

            if step.match_yaw and abs(yaw_err) > 0.008:
                max_wz = min(1.75 * min(self.speed_scale, 2.2), 2.8) if step.carrying else min(3.2 * min(self.speed_scale, 3.0), 4.5)
                w_brake = math.sqrt(2.0 * (0.68 * a_ang) * abs(yaw_err))
                wz_des = math.copysign(min(max_wz, w_brake, 4.2 * abs(yaw_err)), yaw_err)
            else:
                wz_des = 0.0

            self._publish_smooth_cmd(wx_des, wy_des, wz_des, use_gentle)
            return

        if step.kind == 'climb_step':
            # Stabilized Zero-Overlap Dual-Chassis 300 mm step climber onto Level 2 (0 deg pitch + counter-lowering)
            fx = math.cos(step.yaw)
            fy = math.sin(step.yaw)
            lx = -fy
            ly = fx

            past_wall = (self.x - step.wall_x) * fx
            left_err = (step.x - self.x) * lx + (step.y - self.y) * ly
            yaw_err = wrap_angle(step.yaw - self.yaw)
            wz = clamp(3.6 * yaw_err, -0.80, 0.80)
            vy_corr = clamp(2.0 * left_err, -0.18, 0.18)
            phase_elapsed = now - (self.phase_enter_time or now)
            slide_sync_vx = 0.94 * (0.44 * self._act_scale())

            actual_total_slide = self.actual_inner_mid_slide + self.actual_inner_slide

            if phase_elapsed >= 8.0 and now - self.last_watch_time >= 3.0:
                self.last_watch_time = now
                self.get_logger().info(
                    f'[BR ClimbWatch] phase={self.climb_phase} t={phase_elapsed:.1f}s '
                    f'pos=({self.x:+.3f},{self.y:+.3f},{self.z:+.3f}) pitch={math.degrees(self.pitch):+.1f} '
                    f'past_wall={past_wall:+.3f} inner_lift={self.actual_inner_lift:+.3f} inner_slide={actual_total_slide:+.3f}'
                )

            if self.climb_phase == 'approach':
                self.target_camera_mast = self.CAM_MAST_STOWED
                # Drive until mast (+0.239 m) clears L2 wall (-1.500 m) by 2.6 cm (past_wall = -0.265)
                if past_wall < -0.265:
                    vx_app = clamp(3.0 * (-0.265 - past_wall), 0.14, min(0.45 * self._act_scale(), 0.70))
                    wx_app = vx_app * fx + vy_corr * lx
                    wy_app = vx_app * fy + vy_corr * ly
                    self._publish_smooth_cmd(wx_app, wy_app, wz, step.carrying)
                else:
                    self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
                if past_wall >= -0.265 and self.actual_camera_mast <= 0.020:
                    self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
                    self.target_inner_lift = self.INNER_LIFT_JACK
                    self.climb_phase = 'jack_up'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] At L2 wall (x={self.x:.3f}) -> jacking Outer Chassis up +34 cm '
                        '(with CG counter-lowering)'
                    )
                return

            if self.climb_phase == 'jack_up':
                self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
                chassis_rise = max(0.0, self.z - 0.61)
                self.target_lift = clamp(self.LIFT_CLIMB_L2 - chassis_rise, 0.12, self.LIFT_CLIMB_L2)
                if (
                    abs(self.cmd_inner_lift - self.INNER_LIFT_JACK) <= 0.002
                    and self.z >= 0.910
                    and phase_elapsed >= 0.08
                ):
                    self.target_lift = 0.12
                    self.target_inner_slide = self.INNER_SLIDE_FRONT
                    self.climb_phase = 'slide_front'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Outer Chassis elevated (z={self.z:.3f}m, '
                        f'pitch={math.degrees(self.pitch):+.1f} deg, fork_h={self.actual_lift:.2f}m) '
                        '-> sliding front wheels onto L2'
                    )
                return

            if self.climb_phase == 'slide_front':
                self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
                if (
                    abs(self.cmd_inner_slide - self.INNER_SLIDE_FRONT) <= 0.002
                    and abs(actual_total_slide - self.INNER_SLIDE_FRONT) <= 0.020
                    and phase_elapsed >= 0.06
                ):
                    self.target_inner_lift = self.INNER_LIFT_BRIDGE
                    self.climb_phase = 'touch_front'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Front wheels over L2 (x={self.x:.3f}, '
                        f'pitch={math.degrees(self.pitch):+.1f} deg) -> touching down front bridge'
                    )
                return

            if self.climb_phase == 'touch_front':
                self._publish_smooth_cmd(0.0, 0.0, 0.0, step.carrying)
                if abs(self.cmd_inner_lift - self.INNER_LIFT_BRIDGE) <= 0.002 and phase_elapsed >= 0.08:
                    self.target_inner_slide = self.INNER_SLIDE_FULL
                    self.climb_phase = 'slide_full'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Bridge seated (z={self.z:.3f}m) -> gliding all 4 wheels onto L2'
                    )
                return

            if self.climb_phase == 'slide_full':
                # Sync Outer Wheel speed with Inner Slide slew for zero shudder
                still_sliding = abs(self.cmd_inner_slide - self.INNER_SLIDE_FULL) > 0.002
                self._publish_cmd(slide_sync_vx if still_sliding else 0.0, 0.0, 0.0)
                if still_sliding:
                    self.cmd_wx = slide_sync_vx * fx
                    self.cmd_wy = slide_sync_vx * fy
                else:
                    self.cmd_wx = self.cmd_wy = self.cmd_wz = 0.0
                    self.cmd_awx = self.cmd_awy = self.cmd_awz = 0.0
                if (
                    not still_sliding
                    and abs(actual_total_slide - self.INNER_SLIDE_FULL) <= 0.025
                    and phase_elapsed >= 0.08
                ):
                    self.cmd_wx = self.cmd_wy = self.cmd_wz = 0.0
                    self.cmd_awx = self.cmd_awy = self.cmd_awz = 0.0
                    self._publish_cmd(0.0, 0.0, 0.0)
                    self.target_inner_lift = self.INNER_LIFT_STOWED
                    self.climb_phase = 'retract_lift'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] All 4 Outer Wheels on L2 (x={self.x:.3f}, z={self.z:.3f}m, '
                        f'pitch={math.degrees(self.pitch):+.1f} deg) -> retracting Inner Chassis'
                    )
                return

            if self.climb_phase == 'retract_lift':
                self._publish_cmd(0.0, 0.0, 0.0)
                if (
                    abs(self.cmd_inner_lift - self.INNER_LIFT_STOWED) <= 0.002
                    and abs(self.actual_inner_lift - self.INNER_LIFT_STOWED) <= 0.020
                    and phase_elapsed >= 0.06
                ):
                    self.target_inner_slide = self.INNER_SLIDE_HOME
                    self.climb_phase = 'retract_slide'
                    self.phase_enter_time = now
                    self.get_logger().info('[BR Dual-Chassis] Inner Chassis retracted clear -> re-centering slide')
                return

            if self.climb_phase == 'retract_slide':
                self._publish_cmd(0.0, 0.0, 0.0)
                if (
                    abs(self.cmd_inner_slide - self.INNER_SLIDE_HOME) <= 0.002
                    and abs(actual_total_slide - self.INNER_SLIDE_HOME) <= 0.020
                    and phase_elapsed >= 0.06
                ):
                    self.target_camera_mast = self.CAM_MAST_DEPLOYED
                    self.on_l2 = True
                    ok, detail = self._verify_dual_block_grasp(step.block_type)
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Level 2 climb complete! '
                        f'(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f}m, '
                        f'pitch={math.degrees(self.pitch):+.1f} deg, grasp={"OK" if ok else "WARN"}: {detail})'
                    )
                    self._advance()
                return


def main() -> None:
    rclpy.init()
    node = AutoBuilder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node._publish_cmd(0.0, 0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
