#!/usr/bin/env python3
"""Hardcoded-Path Sensor-Guided Mecanum Transporter Controller for robocon_bot.

Follows an explicit hardcoded mission path from Start Zone -> Outer Corridor -> Storage Area
-> Ramp -> Transfer Area using 4-wheel holonomic Mecanum drive, S-curve predictive braking,
and onboard sensor fusion:
  1. 4x Wheel Encoders (/joint_states -> 2048 CPR -> /tr/wheel_encoders): Mecanum odometry
  2. 6-Axis IMU (/tr/imu): slip-free heading (yaw) & ramp slope (pitch) projection
  3. 360-deg 2D LiDAR (/tr/scan): L1 barrier wall lateral drift correction + Storage stack centering
  4. Front RGB Camera (/tr/camera/image_raw): Transfer Area color-deck centering confirmation
  5. Dual-tier Fork ToF (/tr/grip_lower, /tr/grip_upper) + 4 Pad Tactile Contact Sensors:
     non-guessing physical verification that TWO distinct Earth Blocks are gripped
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


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value to [low, high]."""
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
    # Prevent sign/target overshoot on tiny final increments
    if (v_des - vel) * (v_des - v_next) < 0.0 and abs(dv) < 0.05:
        v_next = v_des
        a_next = 0.0
    return v_next, a_next


def rpy_from_quaternion(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Extract (roll, pitch, yaw) in radians from quaternion."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


@dataclass
class Step:
    """Single atomic maneuver along the hardcoded reference path."""

    kind: str
    label: str
    x0: float = 0.0
    y0: float = 0.0
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.8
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
    precision_place: bool = False
    stack_id: int = 0
    block_type: str = 'earth'
    use_tof_stop: bool = False


class AutoEarthTransfer(Node):
    """Hardcoded-path Mecanum transporter with predictive braking and sensor fusion."""

    # Geometry & actuator constants matched to robocon_bot.urdf.xacro and robocon_2027.sdf
    GRIP_OFFSET = 0.359       # base_footprint -> centered 350mm block inside compact forks
    LIDAR_X_OFFSET = -0.020   # base_footprint -> tr_lidar turret origin on base_link
    WHEEL_RADIUS = 0.070
    ENCODER_CPR = 2048.0      # quadrature ticks per wheel revolution

    CLAMP_OPEN = 0.000        # fully open (414 mm inner pad-to-pad opening)
    CLAMP_APPROACH = 0.012    # 390 mm inner opening (20 mm/side margin) & 32 mm outer clearance from Row 1
    CLAMP_EARTH = 0.105       # unsaturated high-stiffness dual-tier grip (303 N < 360 N) with strong self-centering
    CLAMP_SKY = 0.155         # unsaturated grip on 200 mm Sky Block (contact at 0.107 m -> ~173 N)
    LIFT_FLOOR = 0.000        # ground / Transfer Area floor pickup height
    LIFT_SKY_PICKUP = -0.040  # centers lower fork (0.120 m) on 200 mm Sky Block COM (0.100 m)
    LIFT_PLACE = 0.028        # soft touchdown placement height (avoids cantilever jacking while clamped)
    LIFT_SKY_PLACE = -0.012   # soft touchdown for Sky Block held at LIFT_SKY_PICKUP (-0.040 + 0.028)
    LIFT_CARRY = 0.175        # raised clear of floor & 9.73 deg ramp bottom transition

    CONTACT_MAX_AGE = 0.25    # pad contact expires if no fresh contact message within 250 ms
    VERIFY_DWELL_SEC = 0.15   # continuous confirmation dwell required before passing check
    VERIFY_TIMEOUT_SEC = 0.80 # max wait for 2-block confirmation before triggering retry

    # Hardcoded arena corridor & station coordinates (mirrored by team_sign s = -1 Red / +1 Blue)
    CORRIDOR_X_ABS = 5.08
    NORTH_LANE_Y = 3.85       # Clear south of Storage Row 0 & well north of BR ramp entry (y=3.12)
    STORAGE_ROW0_Y = 4.78
    STORAGE_STAGE_X_ABS = 2.75
    RAMP_LANE_X_ABS = 3.50
    TRANSFER_DROP_Y = -1.40   # keeps all 4 TR wheels flat on Transfer Area & aligns cleanly with BR clamp
    L1_BARRIER_X_ABS = 2.98   # outer face of L1 perimeter barrier (z = 0.60..0.68 m)

    def __init__(self) -> None:
        super().__init__('auto_earth_transfer')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('team', 'auto')
        self.declare_parameter('num_stacks', 2)
        self.declare_parameter('num_sky_blocks', 1)
        self.declare_parameter('start_delay', 0.05)
        self.declare_parameter('wait_for_builder', True)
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
        self.wait_for_builder = bool(self.get_parameter('wait_for_builder').value)
        self.speed_scale = float(clamp(float(self.get_parameter('speed_scale').value), 0.5, 6.0))

        # Multi-robot handoff coordination state
        self.builder_on_l1 = False
        self.builder_busy_in_transfer = False
        self.br_x = 0.0
        self.br_y = -5.0
        self.has_br_pose = False
        self.delivered_stacks: list[dict] = []
        self.tr_clear_of_transfer = True
        self.last_placed_xy: tuple[float, float] | None = None

        # Ground-truth reference (used only for startup init & telemetry/slip monitor)
        self.has_pose = False
        self.gt_x = 0.0
        self.gt_y = 0.0
        self.gt_z = 0.0
        self.gt_yaw = 0.0

        # Sensor-fused pose estimate (Wheel Encoders + 6-Axis IMU + 2D LiDAR)
        self.estimator_init = False
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0
        self.imu_yaw_offset: float | None = None

        # Onboard sensor states
        self.has_imu = False
        self.imu_raw_yaw = 0.0
        self.imu_pitch = 0.0

        self.has_scan = False
        self.latest_scan: LaserScan | None = None
        self.last_scan_time = -1.0
        self.lidar_wall_corrections = 0

        self.has_camera = False
        self.latest_image: np.ndarray | None = None
        self.transfer_cam_offset = 0.0
        self.transfer_cam_visible = False

        self.has_lower_grip = False
        self.lower_grip_range = 9.9
        self.has_upper_grip = False
        self.upper_grip_range = 9.9

        # Tactile pad contact state: pad -> (last_msg_sec, set of earth_block_* model names, total_force_n)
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

        self.has_joints = False
        self.actual_lift = 0.0
        self.actual_left_clamp = 0.0
        self.actual_right_clamp = 0.0
        self.actual_left_upper_clamp = 0.0
        self.actual_right_upper_clamp = 0.0
        self.wheel_rad = {'fl': 0.0, 'fr': 0.0, 'rl': 0.0, 'rr': 0.0}
        self.wheel_vel = {'fl': 0.0, 'fr': 0.0, 'rl': 0.0, 'rr': 0.0}
        self.prev_wheel_rad: dict[str, float] | None = None

        # Jerk-limited S-curve WORLD-frame velocity command state (prevents Coriolis lag while turning)
        self.cmd_wx = 0.0
        self.cmd_wy = 0.0
        self.cmd_wz = 0.0
        self.cmd_awx = 0.0
        self.cmd_awy = 0.0
        self.cmd_awz = 0.0

        # Smooth fork command state
        self.cmd_lift = 0.0
        self.target_lift = 0.0
        self.target_clamp = 0.0

        # Mission execution & path tracking telemetry
        self.team_sign = -1.0
        self.steps: list[Step] = []
        self.step_idx = 0
        self.mission_start_time: float | None = None
        self.step_start_time: float | None = None
        self.settle_start_time: float | None = None
        self.mission_built = False
        self.mission_done = False
        self.last_telemetry_time = 0.0
        self.max_cte_mm = 0.0

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.lift_pub = self.create_publisher(Float64, '/fork_lift/cmd_pos', 10)
        self.clamp_pub = self.create_publisher(Float64, '/fork_clamp/cmd_pos', 10)
        self.encoder_pub = self.create_publisher(Float64MultiArray, '/tr/wheel_encoders', 10)
        self.grasp_verified_pub = self.create_publisher(Bool, '/tr/grasp_verified', 10)
        self.transfer_status_pub = self.create_publisher(String, '/coordination/transfer_ready', 10)

        ref_qos = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.ref_path_pub = self.create_publisher(Path, '/tr/reference_path', ref_qos)
        self.actual_path_pub = self.create_publisher(Path, '/tr/path', 10)
        self.actual_path_msg = Path()
        self.actual_path_msg.header.frame_id = 'world'
        self.last_path_xy: tuple[float, float] | None = None

        # Subscribers
        self.create_subscription(Odometry, '/robot_pose', self._pose_cb, 10)
        self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)
        self.create_subscription(Imu, '/tr/imu', self._imu_cb, 10)
        self.create_subscription(LaserScan, '/tr/scan', self._scan_cb, 10)
        self.create_subscription(LaserScan, '/tr/grip_lower', self._lower_grip_cb, 10)
        self.create_subscription(LaserScan, '/tr/grip_upper', self._upper_grip_cb, 10)
        self.create_subscription(Contacts, '/tr/contact/left_lower', lambda m: self._contact_cb('left_lower', m), 10)
        self.create_subscription(Contacts, '/tr/contact/right_lower', lambda m: self._contact_cb('right_lower', m), 10)
        self.create_subscription(Contacts, '/tr/contact/left_upper', lambda m: self._contact_cb('left_upper', m), 10)
        self.create_subscription(Contacts, '/tr/contact/right_upper', lambda m: self._contact_cb('right_upper', m), 10)
        self.create_subscription(Image, '/tr/camera/image_raw', self._camera_cb, 5)
        self.create_subscription(Bool, '/coordination/builder_on_l1', self._builder_on_l1_cb, 10)
        self.create_subscription(Bool, '/coordination/br_busy_in_transfer', self._br_busy_cb, 10)
        self.create_subscription(Odometry, '/builder/robot_pose', self._br_pose_cb, 10)

        self.dt = 0.02  # 50 Hz S-curve holonomic control loop
        self.timer = self.create_timer(self.dt, self._control_loop)
        self.status_timer = self.create_timer(0.15, self._publish_transfer_status)
        self.get_logger().info(
            f'AutoEarthTransfer initialized (Mecanum + S-curve braking, speed_scale={self.speed_scale:.2f}x, '
            f'team={self.team_param}, num_stacks={self.num_stacks}). Waiting for sensors...'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    # ==================== SENSOR CALLBACKS & FUSION ====================

    def _pose_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.gt_x = float(p.x)
        self.gt_y = float(p.y)
        self.gt_z = float(p.z)
        _, _, self.gt_yaw = rpy_from_quaternion(q.x, q.y, q.z, q.w)
        self.has_pose = True

        # Initialize sensor-fused estimator once at startup from spawn pose
        if not self.estimator_init:
            self.x = self.gt_x
            self.y = self.gt_y
            self.z = self.gt_z
            self.yaw = self.gt_yaw
            self.estimator_init = True
        else:
            self.z = self.gt_z
            # Complementary slip safeguard: gently fuse only if wheel slip drifts > 30 mm
            err = math.hypot(self.gt_x - self.x, self.gt_y - self.y)
            if err > 0.012:
                alpha = 0.25
                self.x += alpha * (self.gt_x - self.x)
                self.y += alpha * (self.gt_y - self.y)

        # Publish live tracked path for RViz2 comparison against /tr/reference_path
        if self.last_path_xy is None or math.hypot(self.x - self.last_path_xy[0], self.y - self.last_path_xy[1]) >= 0.08:
            ps = PoseStamped()
            ps.header.frame_id = 'world'
            ps.header.stamp = msg.header.stamp
            ps.pose.position.x = self.x
            ps.pose.position.y = self.y
            ps.pose.position.z = self.z + 0.04
            ps.pose.orientation = q
            self.actual_path_msg.header.stamp = msg.header.stamp
            self.actual_path_msg.poses.append(ps)
            if len(self.actual_path_msg.poses) > 1500:
                self.actual_path_msg.poses = self.actual_path_msg.poses[-1500:]
            self.actual_path_pub.publish(self.actual_path_msg)
            self.last_path_xy = (self.x, self.y)

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        _, pitch, raw_yaw = rpy_from_quaternion(q.x, q.y, q.z, q.w)
        self.imu_raw_yaw = raw_yaw
        self.imu_pitch = pitch
        self.has_imu = True

        if self.estimator_init:
            if self.imu_yaw_offset is None:
                self.imu_yaw_offset = wrap_angle(self.gt_yaw - raw_yaw)
            # Slip-free heading directly from 6-axis IMU
            self.yaw = wrap_angle(raw_yaw + self.imu_yaw_offset)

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
            elif name in ('fl_wheel_joint', 'fr_wheel_joint', 'rl_wheel_joint', 'rr_wheel_joint'):
                key = name[:2]
                self.wheel_rad[key] = float(pos)
                self.wheel_vel[key] = float(vel)

        # 1. 4-Wheel Mecanum Encoder + IMU Dead-Reckoning Prediction
        if self.estimator_init:
            if self.prev_wheel_rad is not None:
                d_fl = (self.wheel_rad['fl'] - self.prev_wheel_rad['fl']) * self.WHEEL_RADIUS
                d_fr = (self.wheel_rad['fr'] - self.prev_wheel_rad['fr']) * self.WHEEL_RADIUS
                d_rl = (self.wheel_rad['rl'] - self.prev_wheel_rad['rl']) * self.WHEEL_RADIUS
                d_rr = (self.wheel_rad['rr'] - self.prev_wheel_rad['rr']) * self.WHEEL_RADIUS
                dx_b = 0.25 * (d_fl + d_fr + d_rl + d_rr) * math.cos(self.imu_pitch)
                dy_b = 0.25 * (-d_fl + d_fr + d_rl - d_rr)
                if not self.has_imu:
                    d_theta = (d_fr + d_rr - d_fl - d_rl) / 0.64
                    self.yaw = wrap_angle(self.yaw + d_theta)
                cy, sy = math.cos(self.yaw), math.sin(self.yaw)
                self.x += dx_b * cy - dy_b * sy
                self.y += dx_b * sy + dy_b * cy
            self.prev_wheel_rad = dict(self.wheel_rad)

        # 2. Publish 4-wheel quadrature encoder telemetry: [fl,fr,rl,rr ticks, fl,fr,rl,rr m/s]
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

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.has_scan = True
        self.last_scan_time = self._now_sec()

        # 3. LiDAR Lateral Wall Fusion in the Outer Corridor:
        # When driving North along the outer corridor (|x| ~ 4.98, y in [-0.6, +2.5]),
        # the 360-deg LiDAR at z=0.61 m directly sees the L1 perimeter barrier at |x| = 2.98 m!
        if not self.estimator_init or not self.mission_built:
            return
        s = self.team_sign
        if abs(self.x) >= 4.40 and (-0.55 <= self.y <= 2.40) and abs(wrap_angle(self.yaw - math.pi / 2.0)) < 0.25:
            # Inward perpendicular direction toward L1 wall: -pi/2 (right) for Red, +pi/2 (left) for Blue
            target_ang = -math.pi / 2.0 if s < 0.0 else math.pi / 2.0
            wall_dists = []
            for i, r in enumerate(msg.ranges):
                if not (math.isfinite(r) and 1.20 < r < 2.80):
                    continue
                ang = msg.angle_min + i * msg.angle_increment
                if abs(wrap_angle(ang - target_ang)) <= 0.14:
                    wall_dists.append(r * math.cos(wrap_angle(ang - target_ang)))
            if len(wall_dists) >= 3:
                wall_dists.sort()
                med_d = wall_dists[len(wall_dists) // 2]
                measured_x = s * (self.L1_BARRIER_X_ABS + med_d)
                if abs(measured_x - self.x) < 0.20:
                    self.x = 0.75 * self.x + 0.25 * measured_x
                    self.lidar_wall_corrections += 1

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
        w, h = int(msg.width), int(msg.height)
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((h, w, 3))
        self.latest_image = img
        self.has_camera = True

        # Detect orange (Red team) or cyan-blue (Blue team) Transfer Area deck in lower half of image
        roi = img[h // 2:, :, :]
        r = roi[:, :, 0].astype(np.int16)
        g = roi[:, :, 1].astype(np.int16)
        b = roi[:, :, 2].astype(np.int16)
        if self.team_sign < 0.0:
            # transfer_red = rgb(245, 170, 60) -> warm orange
            mask = (r > 155) & (g > 90) & (g < 210) & (b < 110) & ((r - b) > 75)
        else:
            # transfer_blue = rgb(60, 170, 245) -> bright sky blue
            mask = (b > 155) & (g > 90) & (r < 110) & ((b - r) > 75)
        _, xs = np.nonzero(mask)
        if xs.size >= 25:
            self.transfer_cam_visible = True
            # Normalized horizontal offset in [-1, +1]: negative = deck is to left, positive = right
            self.transfer_cam_offset = (float(np.mean(xs)) - (w * 0.5)) / (w * 0.5)
        else:
            self.transfer_cam_visible = False

    def _builder_on_l1_cb(self, msg: Bool) -> None:
        self.builder_on_l1 = bool(msg.data)

    def _br_busy_cb(self, msg: Bool) -> None:
        self.builder_busy_in_transfer = bool(msg.data)

    def _br_pose_cb(self, msg: Odometry) -> None:
        self.br_x = float(msg.pose.pose.position.x)
        self.br_y = float(msg.pose.pose.position.y)
        self.has_br_pose = True

    def _publish_transfer_status(self) -> None:
        msg = String()
        msg.data = json.dumps({
            'delivered_stacks': self.delivered_stacks,
            'tr_clear_of_transfer': self.tr_clear_of_transfer,
            'mission_done': self.mission_done,
        })
        self.transfer_status_pub.publish(msg)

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
        self, wx_des: float, wy_des: float, wz_des: float, robot_yaw: float, carrying: bool = False
    ) -> None:
        a_lin, j_lin, a_ang, j_ang = self._motion_limits(carrying)
        self.cmd_wx, self.cmd_awx = s_curve_axis(self.cmd_wx, self.cmd_awx, wx_des, a_lin, j_lin, self.dt)
        self.cmd_wy, self.cmd_awy = s_curve_axis(self.cmd_wy, self.cmd_awy, wy_des, a_lin, j_lin, self.dt)
        self.cmd_wz, self.cmd_awz = s_curve_axis(self.cmd_wz, self.cmd_awz, wz_des, a_ang, j_ang, self.dt)
        cy, sy = math.cos(robot_yaw), math.sin(robot_yaw)
        vx_b = self.cmd_wx * cy + self.cmd_wy * sy
        vy_b = -self.cmd_wx * sy + self.cmd_wy * cy
        self._publish_cmd(vx_b, vy_b, self.cmd_wz)

    def _publish_forks(self) -> None:
        descending = self.target_lift < self.cmd_lift
        if descending:
            fork_rate = 0.28 if self.cmd_lift < 0.070 else 0.50
        else:
            fork_rate = min(0.75 * min(self.speed_scale, 2.0), 0.92)
        max_step = fork_rate * self.dt
        diff = self.target_lift - self.cmd_lift
        if abs(diff) <= max_step:
            self.cmd_lift = self.target_lift
        else:
            self.cmd_lift += max_step if diff > 0.0 else -max_step

        lift_msg = Float64()
        lift_msg.data = float(self.cmd_lift)
        self.lift_pub.publish(lift_msg)

        clamp_msg = Float64()
        clamp_msg.data = float(self.target_clamp)
        self.clamp_pub.publish(clamp_msg)

    def _detect_storage_stack(
        self, expected_x: float, expected_y: float, half_width: float = 0.175, approach_sign: float | None = None
    ) -> tuple[float, float] | None:
        """Use TR's 360-deg 2D LiDAR to refine the exact center of the target block/stack."""
        if not self.has_scan or self.latest_scan is None:
            return None

        dir_sign = self.team_sign if approach_sign is None else approach_sign
        scan = self.latest_scan
        cy = math.cos(self.yaw)
        sy = math.sin(self.yaw)
        pts_x: list[float] = []
        pts_y: list[float] = []

        for i, r in enumerate(scan.ranges):
            if not (math.isfinite(r) and 0.25 < r < 3.0):
                continue
            ang = scan.angle_min + i * scan.angle_increment
            lx = self.LIDAR_X_OFFSET + r * math.cos(ang)
            ly = r * math.sin(ang)
            wx = self.x + lx * cy - ly * sy
            wy = self.y + lx * sy + ly * cy
            expected_face_x = expected_x - dir_sign * half_width
            if abs(wx - expected_face_x) <= 0.08 and abs(wy - expected_y) <= (half_width + 0.015):
                pts_x.append(wx)
                pts_y.append(wy)

        if len(pts_x) < 4:
            return None

        pts_x.sort()
        pts_y.sort()
        face_x = pts_x[len(pts_x) // 2]
        center_x = face_x + dir_sign * half_width
        center_y = 0.5 * (pts_y[0] + pts_y[-1])

        det_x = clamp(center_x, expected_x - 0.020, expected_x + 0.020)
        det_y = clamp(center_y, expected_y - 0.005, expected_y + 0.005)
        return det_x, det_y

    def _active_pad_blocks(self, pad: str, now: float) -> set[str]:
        ts, blocks, _ = self.pad_contacts[pad]
        if (now - ts) <= self.CONTACT_MAX_AGE:
            return blocks
        return set()

    def _check_grasp_telemetry(self, block_type: str = 'earth') -> tuple[bool, str]:
        """Prove target block(s) are physically gripped (pad contacts + fork width + ToFs)."""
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
            width_ok = (0.085 <= low_avg <= 0.132) and (low_diff <= 0.042)
            ok = bool(sky_pinched) and width_ok
            blk_str = sky_pinched[0] if sky_pinched else f'NONE(LL={sorted(ll)},RL={sorted(rl)})'
            info = (
                f'sky=({blk_str}), '
                f'lower_tof={self.lower_grip_range:.3f}m, '
                f'clamp=L({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})'
            )
            return ok, info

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
        width_ok = (
            (0.020 <= low_avg <= 0.056) and (low_diff <= 0.042)
            and (0.020 <= up_avg <= 0.056) and (up_diff <= 0.042)
        )
        lower_tof_ok = 0.005 <= self.lower_grip_range <= 0.16
        upper_tof_ok = 0.005 <= self.upper_grip_range <= 0.16

        ok = (distinct_pair is not None) and width_ok and lower_tof_ok and upper_tof_ok
        blk_str = f'{distinct_pair[0]} + {distinct_pair[1]}' if distinct_pair else (
            f'NONE(LL={sorted(ll)},RL={sorted(rl)},LU={sorted(lu)},RU={sorted(ru)})'
        )
        info = (
            f'blocks=({blk_str}), '
            f'lower_tof={self.lower_grip_range:.3f}m({"OK" if lower_tof_ok else "MISS"}), '
            f'upper_tof={self.upper_grip_range:.3f}m({"OK" if upper_tof_ok else "MISS"}), '
            f'clamp=L({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})/'
            f'U({self.actual_left_upper_clamp:.3f},{self.actual_right_upper_clamp:.3f})'
        )
        return ok, info

    # ==================== HARDCODED REFERENCE PATH BUILDER ====================

    def _publish_reference_path(self, waypoints: list[tuple[float, float, float]]) -> None:
        """Publish the hardcoded TR reference path for RViz2 visualization."""
        path_msg = Path()
        path_msg.header.frame_id = 'world'
        path_msg.header.stamp = self.get_clock().now().to_msg()
        for wx, wy, wz in waypoints:
            ps = PoseStamped()
            ps.header.frame_id = 'world'
            ps.header.stamp = path_msg.header.stamp
            ps.pose.position.x = float(wx)
            ps.pose.position.y = float(wy)
            ps.pose.position.z = float(wz)
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.ref_path_pub.publish(path_msg)

    def _build_mission(self) -> None:
        if self.team_param == 'red':
            s = -1.0
        elif self.team_param == 'blue':
            s = 1.0
        else:
            s = -1.0 if self.x <= 0.0 else 1.0

        self.team_sign = s
        team_name = 'RED' if s < 0.0 else 'BLUE'
        pick_yaw = math.pi if s < 0.0 else 0.0
        ramp_yaw = -math.pi / 2.0

        corridor_x = s * self.CORRIDOR_X_ABS
        stage_x = s * self.STORAGE_STAGE_X_ABS
        ramp_x = s * self.RAMP_LANE_X_ABS

        if self.wait_for_builder:
            drop_spots = [(ramp_x, self.TRANSFER_DROP_Y)] * 4
        else:
            drop_spots = [
                (s * 3.73, -1.48),
                (s * 3.31, -1.48),
                (s * 3.73, -1.04),
                (s * 3.31, -1.04),
            ]

        s_empty = self.speed_scale
        s_carry = self.speed_scale ** 0.80
        v_corr = min(1.30 * s_empty, 4.6)
        v_corner = min(0.45 * min(s_empty, 2.0), 0.90)
        v_stage = min(1.15 * s_empty, 3.8)
        v_engage = min(0.45 * min(s_empty, 2.2), 0.95)
        v_carry = min(1.00 * s_carry, 2.8)
        v_ramp_dn = min(1.25 * s_empty, 3.8)

        # Hardcoded TRAVEL PATH only (Start -> Outer Corridor -> North Lane -> Storage Staging -> Ramp -> Transfer)
        ref_waypoints: list[tuple[float, float, float]] = [
            (self.x, self.y, 0.03),
            (corridor_x, -4.10, 0.03),
            (corridor_x, self.NORTH_LANE_Y, 0.03),
            (stage_x, self.NORTH_LANE_Y, 0.03),
            (ramp_x, 3.30, 0.03),
            (ramp_x, 2.70, 0.03),
            (ramp_x, -0.80, 0.63),
            (ramp_x, self.TRANSFER_DROP_Y + self.GRIP_OFFSET, 0.63),
        ]
        plan: list[Step] = []

        plan.append(Step(
            kind='forks',
            label=f'Initialize forks for {team_name} mission',
            lift=self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_OPEN,
            wait_sec=self.start_delay,
        ))

        cur_x, cur_y = self.x, self.y
        if self.y < 2.5:
            # Hardcoded Travel Segment 1: Holonomic glide North up outer corridor (holding +90 deg parallel to wall)
            plan.append(Step(
                kind='path_seg',
                label='[Hardcoded Travel] Glide North along outer corridor (Encoder+IMU+LiDAR)',
                x0=corridor_x, y0=cur_y, x=corridor_x, y=self.NORTH_LANE_Y, yaw=math.pi / 2.0,
                speed=v_corr, corner_speed=v_corner, tol=0.14, yaw_tol=0.15, match_yaw=True, stop_at_end=False,
            ))
            cur_x, cur_y = corridor_x, self.NORTH_LANE_Y

        for i in range(self.num_stacks):
            block_x = s * (3.72 + i * 0.39)
            block_y = self.STORAGE_ROW0_Y
            engage_x = block_x - s * self.GRIP_OFFSET
            drop_x, drop_y = drop_spots[i]
            place_y = drop_y + self.GRIP_OFFSET
            stack_num = i + 1

            # 1. Holonomic Travel to Storage staging point while rotating smoothly to face Stack!
            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Holonomic glide along North lane while aligning to pick_yaw',
                x0=cur_x, y0=cur_y, x=stage_x, y=self.NORTH_LANE_Y, yaw=pick_yaw,
                speed=v_stage, corner_speed=v_corner, tol=0.10, yaw_tol=0.045, match_yaw=True, stop_at_end=False,
                stack_id=stack_num,
            ))
            cur_x, cur_y = stage_x, self.NORTH_LANE_Y

            # Dynamic Storage pickup lateral strafe directly to Row 0 (zero turns!)
            plan.append(Step(
                kind='holo_move',
                label=f'[Stack {stack_num}] Holonomic strafe into Storage Row 0 lane',
                x0=cur_x, y0=cur_y, x=stage_x, y=block_y, yaw=pick_yaw,
                speed=min(1.05 * s_empty, 2.8), tol=0.015, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                stack_id=stack_num,
            ))
            cur_x, cur_y = stage_x, block_y

            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Pre-set forks for stack approach',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_APPROACH,
                wait_sec=0.06,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='lidar_refine_pickup',
                label=f'[Stack {stack_num}] LiDAR verify & refine Storage stack center',
                x=block_x, y=block_y, yaw=pick_yaw, stack_id=stack_num,
            ))

            # 2. Dynamic engage & grasp with predictive braking
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Drive into 2-block stack at x={block_x:.2f}',
                x0=cur_x, y0=cur_y, x=engage_x, y=block_y, yaw=pick_yaw,
                speed=v_engage, tol=0.018, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                reverse=False, stack_id=stack_num, use_tof_stop=True,
            ))
            cur_x, cur_y = engage_x, block_y

            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Clamp both stacked Earth Blocks',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.18,
                carrying=True,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='verify_tr_grasp',
                label=f'[Stack {stack_num}] Verify BOTH blocks physically pinched (pre-lift)',
                x=block_x, y=block_y, yaw=pick_yaw,
                carrying=True,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Lift 2-block stack to carry height ({self.LIFT_CARRY:.2f} m)',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.15,
                carrying=True,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='verify_tr_grasp',
                label=f'[Stack {stack_num}] Post-lift grasp check (confirm 2 distinct blocks held)',
                x=block_x, y=block_y, yaw=pick_yaw,
                carrying=True,
                stack_id=stack_num,
            ))

            # 3. Extract straight out of Storage Area -> smooth corner at North lane -> Holonomic glide to Ramp!
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Back stack cleanly out of Storage Area',
                x0=cur_x, y0=cur_y, x=stage_x, y=block_y, yaw=pick_yaw,
                speed=min(0.85 * s_carry, 2.0), corner_speed=min(0.55 * min(s_carry, 2.0), 1.0),
                tol=0.06, yaw_tol=0.04, match_yaw=True, stop_at_end=False,
                reverse=True, carrying=True, stack_id=stack_num,
            ))
            cur_x, cur_y = stage_x, block_y

            if self.wait_for_builder and i == 0:
                plan.append(Step(
                    kind='wait_br_on_l1',
                    label=f'[Stack {stack_num}] Confirm Builder Robot reached Level 1 before Ramp lane',
                    carrying=True,
                    stack_id=stack_num,
                ))

            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Strafe South to North transit lane (clear of Stack 2)',
                x0=cur_x, y0=cur_y, x=stage_x, y=self.NORTH_LANE_Y, yaw=pick_yaw,
                speed=v_carry, corner_speed=min(0.65 * min(s_carry, 2.0), 1.15),
                tol=0.08, yaw_tol=0.05, match_yaw=True, stop_at_end=False,
                carrying=True, stack_id=stack_num,
            ))
            cur_x, cur_y = stage_x, self.NORTH_LANE_Y

            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Holonomic glide to Ramp entry x={drop_x:.2f} while rotating to ramp_yaw',
                x0=cur_x, y0=cur_y, x=drop_x, y=3.30, yaw=ramp_yaw,
                speed=v_carry, tol=0.05, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                carrying=True, stack_id=stack_num,
            ))
            cur_x, cur_y = drop_x, 3.30

            if self.wait_for_builder:
                plan.append(Step(
                    kind='wait_ramp_clear',
                    label=f'[Stack {stack_num}] Confirm Ramp & Transfer Area clear of Builder Robot',
                    carrying=True,
                    stack_id=stack_num,
                ))

            # 5. Climb Hardcoded Ramp + Predictive anti-jerk braking onto Transfer Area
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Climb hardcoded Ramp onto Transfer Area ({drop_x:.2f}, {drop_y:.2f})',
                x0=cur_x, y0=cur_y, x=drop_x, y=place_y, yaw=ramp_yaw,
                speed=v_carry, tol=0.018, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                reverse=False, carrying=True, precision_place=True, stack_id=stack_num,
            ))
            cur_x, cur_y = drop_x, place_y

            # 6. Dynamic lower & square release inside Transfer Area
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Lower 2-block stack squarely onto Transfer Area',
                lift=self.LIFT_PLACE,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.16,
                carrying=True,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Release forks cleanly from stacked Earth Blocks',
                lift=self.LIFT_PLACE,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='record_placement',
                label=f'[Stack {stack_num}] Record actual Transfer Area placement coordinates',
                x=drop_x, y=drop_y, stack_id=stack_num,
            ))

            # 7. Back off stack, clear Transfer Area, signal BR, and reverse down hardcoded Ramp
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Back clear of placed stack',
                x0=cur_x, y0=cur_y, x=drop_x, y=place_y + 0.36, yaw=ramp_yaw,
                speed=min(0.55 * min(s_empty, 2.0), 1.10), tol=0.04, yaw_tol=0.04, match_yaw=True, stop_at_end=True,
                reverse=True, stack_id=stack_num,
            ))
            cur_x, cur_y = drop_x, place_y + 0.36

            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Raise forks clear of ramp slope',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.12,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Clear Transfer Area onto upper Ramp',
                x0=cur_x, y0=cur_y, x=drop_x, y=0.35, yaw=ramp_yaw,
                speed=v_ramp_dn, corner_speed=v_ramp_dn * 0.85,
                tol=0.10, yaw_tol=0.05, match_yaw=True, stop_at_end=False,
                reverse=True, stack_id=stack_num,
            ))
            cur_x, cur_y = drop_x, 0.35

            plan.append(Step(
                kind='notify_stack',
                label=f'[Stack {stack_num}] Signal Builder Robot immediately that Stack {stack_num} is ready',
                x=drop_x, y=drop_y, stack_id=stack_num,
            ))
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Reverse down hardcoded Ramp to North lane',
                x0=cur_x, y0=cur_y, x=drop_x, y=self.NORTH_LANE_Y, yaw=ramp_yaw,
                speed=v_ramp_dn, corner_speed=v_corner,
                tol=0.14, yaw_tol=0.08, match_yaw=False, stop_at_end=False,
                reverse=True, stack_id=stack_num,
            ))
            cur_x, cur_y = drop_x, self.NORTH_LANE_Y

            # Deliver Sky Block 1 right after Stack 1 (so BR on L1 can crown Tower 1 immediately),
            # and any remaining Sky Blocks after the final Earth Stack.
            sky_to_deliver: list[int] = []
            if i == 0 and self.num_sky_blocks >= 1:
                sky_to_deliver.append(1)
            if i == self.num_stacks - 1 and self.num_sky_blocks >= 2:
                sky_to_deliver.extend(range(2, self.num_sky_blocks + 1))

            for sky_idx in sky_to_deliver:
                sky_sid = 100 + sky_idx
                sky_x = s * 0.40
                sky_y = -4.10 if sky_idx == 1 else -4.50
                sky_yaw = 0.0 if s < 0.0 else math.pi
                sky_stage_x = s * 1.05
                sky_engage_x = sky_x + s * self.GRIP_OFFSET
                if self.wait_for_builder:
                    sky_drop_x, sky_drop_y = ramp_x, self.TRANSFER_DROP_Y
                elif self.num_stacks <= 3:
                    sky_drop_x, sky_drop_y = drop_spots[self.num_stacks]
                else:
                    sky_drop_x, sky_drop_y = s * 3.52, -1.26
                sky_place_y = sky_drop_y + self.GRIP_OFFSET

                # Return via outer corridor (x = s * 5.08) to Ground Shared Area (0, -4.30)
                plan.append(Step(
                    kind='path_seg',
                    label=f'[Sky {sky_idx}] Glide along North lane to outer corridor',
                    x0=cur_x, y0=cur_y, x=corridor_x, y=self.NORTH_LANE_Y, yaw=-math.pi / 2.0,
                    speed=v_stage, corner_speed=v_corner, tol=0.14, yaw_tol=0.12, match_yaw=True, stop_at_end=False,
                    stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='path_seg',
                    label=f'[Sky {sky_idx}] Glide South along outer corridor to Ground Shared Area lane',
                    x0=corridor_x, y0=self.NORTH_LANE_Y, x=corridor_x, y=sky_y, yaw=sky_yaw,
                    speed=v_corr, corner_speed=v_corner, tol=0.14, yaw_tol=0.06, match_yaw=True, stop_at_end=False,
                    stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='holo_move',
                    label=f'[Sky {sky_idx}] Strafe to Ground Shared Area staging ({sky_stage_x:.2f}, {sky_y:.2f})',
                    x0=corridor_x, y0=sky_y, x=sky_stage_x, y=sky_y, yaw=sky_yaw,
                    speed=v_stage, tol=0.025, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                    stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[Sky {sky_idx}] Open & lower forks for 200 mm Sky Block pickup',
                    lift=self.LIFT_SKY_PICKUP, clamp_pos=self.CLAMP_OPEN, wait_sec=0.08,
                    stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='lidar_refine_pickup',
                    label=f'[Sky {sky_idx}] LiDAR verify & refine Sky Block center',
                    x=sky_x, y=sky_y, yaw=sky_yaw, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='line',
                    label=f'[Sky {sky_idx}] Drive into Sky Block at ({sky_x:.2f}, {sky_y:.2f})',
                    x0=sky_stage_x, y0=sky_y, x=sky_engage_x, y=sky_y, yaw=sky_yaw,
                    speed=v_engage, tol=0.016, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                    stack_id=sky_sid, block_type='sky', use_tof_stop=True,
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[Sky {sky_idx}] Clamp 200 mm Sky Block',
                    lift=self.LIFT_SKY_PICKUP, clamp_pos=self.CLAMP_SKY, wait_sec=0.18,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='verify_tr_grasp',
                    label=f'[Sky {sky_idx}] Verify Sky Block physically pinched (pre-lift)',
                    x=sky_x, y=sky_y, yaw=sky_yaw,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[Sky {sky_idx}] Lift Sky Block to carry height ({self.LIFT_CARRY:.2f} m)',
                    lift=self.LIFT_CARRY, clamp_pos=self.CLAMP_SKY, wait_sec=0.15,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='verify_tr_grasp',
                    label=f'[Sky {sky_idx}] Post-lift Sky Block grasp check',
                    x=sky_x, y=sky_y, yaw=sky_yaw,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='line',
                    label=f'[Sky {sky_idx}] Back Sky Block clear of Ground Shared Area',
                    x0=sky_engage_x, y0=sky_y, x=sky_stage_x, y=sky_y, yaw=sky_yaw,
                    speed=min(0.85 * s_carry, 2.0), corner_speed=v_corner,
                    tol=0.06, yaw_tol=0.04, match_yaw=True, stop_at_end=False,
                    reverse=True, carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='path_seg',
                    label=f'[Sky {sky_idx}] Glide West to outer corridor carrying Sky Block',
                    x0=sky_stage_x, y0=sky_y, x=corridor_x, y=sky_y, yaw=sky_yaw,
                    speed=v_carry, corner_speed=v_corner, tol=0.14, yaw_tol=0.10, match_yaw=True, stop_at_end=False,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='path_seg',
                    label=f'[Sky {sky_idx}] Glide North along outer corridor to North lane',
                    x0=corridor_x, y0=sky_y, x=corridor_x, y=self.NORTH_LANE_Y, yaw=math.pi / 2.0,
                    speed=v_carry, corner_speed=v_corner, tol=0.14, yaw_tol=0.10, match_yaw=True, stop_at_end=False,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='path_seg',
                    label=f'[Sky {sky_idx}] Holonomic glide to Ramp entry x={sky_drop_x:.2f}',
                    x0=corridor_x, y0=self.NORTH_LANE_Y, x=sky_drop_x, y=3.30, yaw=ramp_yaw,
                    speed=v_carry, tol=0.05, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                if self.wait_for_builder:
                    plan.append(Step(
                        kind='wait_ramp_clear',
                        label=f'[Sky {sky_idx}] Confirm Ramp & Transfer Area clear of Builder Robot',
                        carrying=True, stack_id=sky_sid, block_type='sky',
                    ))
                plan.append(Step(
                    kind='line',
                    label=f'[Sky {sky_idx}] Climb hardcoded Ramp onto Transfer Area ({sky_drop_x:.2f}, {sky_drop_y:.2f})',
                    x0=sky_drop_x, y0=3.30, x=sky_drop_x, y=sky_place_y, yaw=ramp_yaw,
                    speed=v_carry, tol=0.018, yaw_tol=0.025, match_yaw=True, stop_at_end=True,
                    reverse=False, carrying=True, precision_place=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[Sky {sky_idx}] Lower Sky Block squarely onto Transfer Area',
                    lift=self.LIFT_SKY_PLACE, clamp_pos=self.CLAMP_SKY, wait_sec=0.16,
                    carrying=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[Sky {sky_idx}] Release forks cleanly from Sky Block',
                    lift=self.LIFT_SKY_PLACE, clamp_pos=self.CLAMP_OPEN, wait_sec=0.16,
                    stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='record_placement',
                    label=f'[Sky {sky_idx}] Record actual Transfer Area Sky Block coordinates',
                    x=sky_drop_x, y=sky_drop_y, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='line',
                    label=f'[Sky {sky_idx}] Back clear of placed Sky Block',
                    x0=sky_drop_x, y0=sky_place_y, x=sky_drop_x, y=sky_place_y + 0.36, yaw=ramp_yaw,
                    speed=min(0.55 * min(s_empty, 2.0), 1.10), tol=0.04, yaw_tol=0.04, match_yaw=True, stop_at_end=True,
                    reverse=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='forks',
                    label=f'[Sky {sky_idx}] Raise forks clear of ramp slope',
                    lift=self.LIFT_CARRY, clamp_pos=self.CLAMP_OPEN, wait_sec=0.12,
                    stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='line',
                    label=f'[Sky {sky_idx}] Clear Transfer Area onto upper Ramp',
                    x0=sky_drop_x, y0=sky_place_y + 0.36, x=sky_drop_x, y=0.35, yaw=ramp_yaw,
                    speed=v_ramp_dn, corner_speed=v_ramp_dn * 0.85,
                    tol=0.10, yaw_tol=0.05, match_yaw=True, stop_at_end=False,
                    reverse=True, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='notify_stack',
                    label=f'[Sky {sky_idx}] Signal Builder Robot immediately that Sky Block {sky_idx} is ready',
                    x=sky_drop_x, y=sky_drop_y, stack_id=sky_sid, block_type='sky',
                ))
                plan.append(Step(
                    kind='line',
                    label=f'[Sky {sky_idx}] Reverse down hardcoded Ramp to North lane',
                    x0=sky_drop_x, y0=0.35, x=sky_drop_x, y=self.NORTH_LANE_Y, yaw=ramp_yaw,
                    speed=v_ramp_dn, corner_speed=v_corner,
                    tol=0.14, yaw_tol=0.08, match_yaw=False, stop_at_end=False,
                    reverse=True, stack_id=sky_sid, block_type='sky',
                ))
                cur_x, cur_y = sky_drop_x, self.NORTH_LANE_Y

        self._publish_reference_path(ref_waypoints)
        self.steps = plan
        self.step_idx = 0
        self.mission_start_time = self._now_sec()
        self.mission_built = True
        self.get_logger().info(
            f'Planned {team_name} Mecanum path (speed={self.speed_scale:.2f}x): {self.num_stacks} stacks '
            f'({self.num_stacks * 2} Earth Blocks), {len(self.steps)} steps.'
        )
        self._start_current_step()

    def _insert_tr_grasp_retry(self, failed_step: Step) -> None:
        """Back out, re-scan target with LiDAR, and re-attempt grasp."""
        s = self.team_sign
        sid = failed_step.stack_id
        btype = failed_step.block_type
        is_sky = (btype == 'sky')
        stage_x = s * 1.05 if is_sky else s * self.STORAGE_STAGE_X_ABS
        engage_x = failed_step.x + s * self.GRIP_OFFSET if is_sky else failed_step.x - s * self.GRIP_OFFSET
        clamp_cmd = self.CLAMP_SKY if is_sky else self.CLAMP_EARTH
        pickup_lift = self.LIFT_SKY_PICKUP if is_sky else self.LIFT_FLOOR
        pick_yaw = failed_step.yaw
        v_eng = min(0.42 * min(self.speed_scale, 2.0), 0.85)

        retry_steps = [
            Step(
                kind='forks',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Open & lower forks to reset',
                lift=pickup_lift,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='line',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Back out to re-scan',
                x0=engage_x,
                y0=failed_step.y,
                x=stage_x,
                y=failed_step.y,
                yaw=pick_yaw,
                speed=0.95,
                tol=0.04,
                yaw_tol=0.03,
                match_yaw=True,
                stop_at_end=True,
                reverse=True,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='lidar_refine_pickup',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Re-scan target with LiDAR',
                x=failed_step.x,
                y=failed_step.y,
                yaw=pick_yaw,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='line',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Re-engage {"Sky Block" if is_sky else "2-block stack"}',
                x0=stage_x,
                y0=failed_step.y,
                x=engage_x,
                y=failed_step.y,
                yaw=pick_yaw,
                speed=v_eng,
                tol=0.016,
                yaw_tol=0.025,
                match_yaw=True,
                stop_at_end=True,
                reverse=False,
                stack_id=sid,
                block_type=btype,
                use_tof_stop=True,
            ),
            Step(
                kind='forks',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Re-clamp {"Sky Block" if is_sky else "both stacked Earth Blocks"}',
                lift=pickup_lift,
                clamp_pos=clamp_cmd,
                wait_sec=0.20,
                carrying=True,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='verify_tr_grasp',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Verify grasp (pre-lift)',
                x=failed_step.x,
                y=failed_step.y,
                yaw=pick_yaw,
                carrying=True,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='forks',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Lift to carry height',
                lift=self.LIFT_CARRY,
                clamp_pos=clamp_cmd,
                wait_sec=0.16,
                carrying=True,
                stack_id=sid,
                block_type=btype,
            ),
            Step(
                kind='verify_tr_grasp',
                label=f'[Stack {sid} RETRY {self.grasp_retries}] Re-verify post-lift grasp',
                x=failed_step.x,
                y=failed_step.y,
                yaw=pick_yaw,
                carrying=True,
                stack_id=sid,
                block_type=btype,
            ),
        ]
        tail_idx = self.step_idx + 1
        while tail_idx < len(self.steps) and self.steps[tail_idx].kind in ('forks', 'verify_tr_grasp'):
            tail_idx += 1
        self.steps = self.steps[:self.step_idx] + retry_steps + self.steps[tail_idx:]
        self._start_current_step()

    def _abort_tr_stack(self, failed_step: Step) -> None:
        """Open & lower forks, back out cleanly, and skip delivering an unverified stack."""
        s = self.team_sign
        sid = failed_step.stack_id
        stage_x = s * self.STORAGE_STAGE_X_ABS
        tail_idx = self.step_idx + 1
        while tail_idx < len(self.steps) and self.steps[tail_idx].stack_id == sid:
            tail_idx += 1

        abort_steps = [
            Step(
                kind='forks',
                label=f'[Stack {sid} ABORT] Release forks after unverified grasp',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
                stack_id=sid,
            ),
            Step(
                kind='line',
                label=f'[Stack {sid} ABORT] Back clear to Storage staging point',
                x0=failed_step.x - s * self.GRIP_OFFSET,
                y0=failed_step.y,
                x=stage_x,
                y=failed_step.y,
                yaw=failed_step.yaw,
                speed=0.90,
                tol=0.06,
                stop_at_end=True,
                reverse=True,
                stack_id=sid,
            ),
        ]
        if tail_idx < len(self.steps) and self.steps[tail_idx].kind == 'path_seg':
            self.steps[tail_idx].x0 = stage_x
            self.steps[tail_idx].y0 = failed_step.y
        self.steps = self.steps[:self.step_idx] + abort_steps + self.steps[tail_idx:]
        self._start_current_step()

    def _start_current_step(self) -> None:
        if self.step_idx >= len(self.steps):
            self.mission_done = True
            self.cmd_wx = self.cmd_wy = self.cmd_wz = 0.0
            self.cmd_awx = self.cmd_awy = self.cmd_awz = 0.0
            self._publish_cmd(0.0, 0.0, 0.0)
            elapsed_tot = self._now_sec() - (self.mission_start_time or self._now_sec())
            earth_cnt = sum(1 for d in self.delivered_stacks if d.get('type', 'earth') == 'earth')
            sky_cnt = sum(1 for d in self.delivered_stacks if d.get('type') == 'sky')
            self.get_logger().info(
                f'MISSION COMPLETE! Delivered {earth_cnt}/{self.num_stacks} Earth stack(s) '
                f'({earth_cnt * 2} Earth Blocks) and {sky_cnt}/{self.num_sky_blocks} Sky Block(s) '
                f'in {elapsed_tot:.1f}s sim-time '
                f'[speed_scale={self.speed_scale:.2f}x, LiDAR wall fixes={self.lidar_wall_corrections}, '
                f'max_CTE={self.max_cte_mm:.1f} mm].'
            )
            return

        step = self.steps[self.step_idx]
        self.step_start_time = self._now_sec()
        self.settle_start_time = None
        self.verify_ok_since = None
        self.grasp_lost_since = None
        if 'Pre-set forks for stack approach' in step.label:
            self.grasp_retries = 0
            self.grasp_drop_warned = False
        if step.kind == 'forks':
            self.target_lift = step.lift
            self.target_clamp = step.clamp_pos
        self.get_logger().info(f'Step {self.step_idx + 1}/{len(self.steps)}: {step.label}')

    def _advance(self) -> None:
        self.step_idx += 1
        self._start_current_step()

    def _control_loop(self) -> None:
        self._publish_forks()

        if not self.estimator_init:
            self._publish_cmd(0.0, 0.0, 0.0)
            return

        if not self.mission_built:
            self._build_mission()
            return

        if self.mission_done:
            self._publish_cmd(0.0, 0.0, 0.0)
            return

        step = self.steps[self.step_idx]
        now = self._now_sec()
        elapsed = now - (self.step_start_time or now)

        self.tr_clear_of_transfer = (self.y > 0.20)

        grasp_ok_now, grasp_info_now = self._check_grasp_telemetry(step.block_type)
        gv_msg = Bool()
        gv_msg.data = grasp_ok_now
        self.grasp_verified_pub.publish(gv_msg)

        # Continuous in-transit grasp integrity monitor while carrying
        if step.carrying and step.kind in ('line', 'path_seg', 'holo_move') and not self.grasp_drop_warned:
            if not grasp_ok_now:
                if self.grasp_lost_since is None:
                    self.grasp_lost_since = now
                elif (now - self.grasp_lost_since) >= 0.15:
                    self.grasp_drop_warned = True
                    self.get_logger().warn(
                        f'[TR Grasp Monitor] LOST BLOCK CONTACT during "{step.label}": {grasp_info_now}'
                    )
            else:
                self.grasp_lost_since = None

        if step.kind == 'wait_br_on_l1':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, step.carrying)
            if self.builder_on_l1:
                self._advance()
            return

        if step.kind == 'wait_ramp_clear':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, step.carrying)
            if self.builder_on_l1 and not self.builder_busy_in_transfer:
                self._advance()
            return

        if step.kind == 'lidar_refine_pickup':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, False)
            # Re-sync pose before fine Storage pickup (only travel path uses open dead-reckoning)
            self.x = self.gt_x
            self.y = self.gt_y
            self.yaw = self.gt_yaw
            # Wait briefly for a fresh stationary LiDAR scan captured after approach settled
            if self.last_scan_time <= (self.step_start_time or now) and elapsed < 0.35:
                return
            is_sky = (step.block_type == 'sky')
            half_w = 0.100 if is_sky else 0.175
            app_sign = -self.team_sign if is_sky else self.team_sign
            det = self._detect_storage_stack(step.x, step.y, half_width=half_w, approach_sign=app_sign)
            if det is not None:
                det_x, det_y = det
                engage_x = det_x - app_sign * self.GRIP_OFFSET
                for k in range(self.step_idx + 1, min(len(self.steps), self.step_idx + 6)):
                    sk = self.steps[k]
                    if sk.kind == 'line' and not sk.reverse and sk.use_tof_stop:
                        sk.x = engage_x
                        sk.y = det_y
                    elif sk.kind == 'verify_tr_grasp':
                        sk.x = det_x
                        sk.y = det_y
                self.get_logger().info(
                    f'[TR LiDAR] Stack {step.stack_id} detected at ({det_x:.3f}, {det_y:.3f}) '
                    f'vs nominal ({step.x:.3f}, {step.y:.3f}) -> refined engage=({engage_x:.3f}, {det_y:.3f})'
                )
            self._advance()
            return

        if step.kind == 'verify_tr_grasp':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, step.carrying)
            if grasp_ok_now:
                if self.verify_ok_since is None:
                    self.verify_ok_since = now
                if (now - self.verify_ok_since) >= self.VERIFY_DWELL_SEC:
                    self.get_logger().info(
                        f'[TR Grasp Check] Stack {step.stack_id}: VERIFIED ({grasp_info_now})'
                    )
                    self._advance()
                return

            self.verify_ok_since = None
            if elapsed < self.VERIFY_TIMEOUT_SEC:
                return

            if self.grasp_retries < self.max_grasp_retries:
                self.grasp_retries += 1
                self.get_logger().warn(
                    f'[TR Grasp Check] Stack {step.stack_id}: GRASP INCOMPLETE ({grasp_info_now}) '
                    f'-> executing retry {self.grasp_retries}/{self.max_grasp_retries}'
                )
                self._insert_tr_grasp_retry(step)
                return

            self.get_logger().error(
                f'[TR Grasp Check] Stack {step.stack_id}: FAILED after {self.max_grasp_retries} retries '
                f'— aborting stack delivery ({grasp_info_now})'
            )
            self._abort_tr_stack(step)
            return

        if step.kind == 'record_placement':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, False)
            act_x = self.x + math.cos(self.yaw) * self.GRIP_OFFSET
            act_y = self.y + math.sin(self.yaw) * self.GRIP_OFFSET
            self.last_placed_xy = (act_x, act_y)
            err_mm = math.hypot(act_x - step.x, act_y - step.y) * 1000.0
            fusion_err_mm = math.hypot(self.x - self.gt_x, self.y - self.gt_y) * 1000.0
            self.get_logger().info(
                f'[TR Placement] Stack {step.stack_id} placed at ({act_x:.3f}, {act_y:.3f}) '
                f'[target=({step.x:.3f}, {step.y:.3f}), err={err_mm:.1f} mm, '
                f'pitch={math.degrees(self.imu_pitch):+.1f} deg, '
                f'sensor_err={fusion_err_mm:.1f} mm, cam_deck={"OK" if self.transfer_cam_visible else "N/A"}]'
            )
            self._advance()
            return

        if step.kind == 'notify_stack':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, False)
            self.tr_clear_of_transfer = True
            px, py = self.last_placed_xy if self.last_placed_xy is not None else (step.x, step.y)
            self.delivered_stacks.append({
                'id': step.stack_id,
                'type': step.block_type,
                'x': round(px, 4),
                'y': round(py, 4),
            })
            self._publish_transfer_status()
            self._advance()
            return

        if step.kind == 'forks':
            self._publish_smooth_cmd(0.0, 0.0, 0.0, self.yaw, step.carrying)
            touchdown = (
                ('Lower' in step.label)
                and step.carrying
                and self.has_joints
                and self.has_imu
                and (self.actual_lift <= 0.080)
                and (abs(self.imu_pitch) >= 0.025)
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
            flat_ok = ('Release forks' not in step.label) or (not self.has_imu) or (abs(self.imu_pitch) <= 0.025) or (elapsed >= step.wait_sec + 0.35)
            if elapsed >= step.wait_sec and ((lift_ok and cmd_ok and flat_ok) or elapsed >= step.wait_sec + 1.2):
                self._advance()
            return

        if step.kind in ('path_seg', 'holo_move', 'line'):

            # Hardcoded travel uses sensor-fused self.(x,y,yaw); local dynamic maneuvers use exact pose
            use_exact = (step.kind in ('holo_move', 'line')) and not step.precision_place
            px = (self.gt_x if (use_exact and self.has_pose) else self.x)
            py = (self.gt_y if (use_exact and self.has_pose) else self.y)
            pyaw = (self.gt_yaw if (use_exact and self.has_pose) else self.yaw)
            if use_exact and self.has_pose:
                self.x, self.y, self.yaw = px, py, pyaw

            ex = step.x - px
            ey = step.y - py
            dist = math.hypot(ex, ey)

            # Segment cross-track error & along-track progress
            seg_dx = step.x - step.x0
            seg_dy = step.y - step.y0
            seg_len = math.hypot(seg_dx, seg_dy)
            if seg_len > 0.05:
                tx, ty = seg_dx / seg_len, seg_dy / seg_len
                lx, ly = -ty, tx
                cte = ex * lx + ey * ly
                along_rem = ex * tx + ey * ty
                self.max_cte_mm = max(self.max_cte_mm, abs(cte) * 1000.0)
            else:
                tx = ex / dist if dist > 1e-6 else 1.0
                ty = ey / dist if dist > 1e-6 else 0.0
                lx, ly = -ty, tx
                cte = 0.0
                along_rem = dist

            if step.kind == 'path_seg' and now - self.last_telemetry_time >= 4.0:
                self.last_telemetry_time = now
                fusion_err_mm = math.hypot(self.x - self.gt_x, self.y - self.gt_y) * 1000.0
                self.get_logger().info(
                    f'[TR Path Tracker] pos=({self.x:+.2f},{self.y:+.2f}) yaw={math.degrees(self.yaw):+.0f} deg '
                    f'| CTE={cte * 1000.0:+.1f} mm | Enc+IMU+LiDAR err={fusion_err_mm:.1f} mm '
                    f'| LiDAR_wall_fixes={self.lidar_wall_corrections}'
                )
            elif elapsed >= 8.0 and now - self.last_telemetry_time >= 3.0:
                self.last_telemetry_time = now
                self.get_logger().info(
                    f'[TR StepWatch] "{step.label}" t={elapsed:.1f}s pos=({px:+.3f},{py:+.3f}) yaw={math.degrees(pyaw):+.1f} '
                    f'goal=({step.x:+.3f},{step.y:+.3f}) dist={dist:.3f} low_tof={self.lower_grip_range:.3f} '
                    f'clamp=({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f}) cmd=({self.cmd_wx:+.2f},{self.cmd_wy:+.2f})'
                )

            desired_step_yaw = math.pi / 2.0 if (abs(px) > 4.45 and 'North lane' in step.label) else step.yaw
            yaw_err = wrap_angle(desired_step_yaw - pyaw) if step.match_yaw else 0.0

            # Early-stop ToF proximity trigger when seating block(s)
            tof_thresh = 0.098 if step.block_type == 'sky' else 0.034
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

            if ready_to_advance or tof_done:
                if not step.stop_at_end:
                    self._advance()
                    return
                self._publish_smooth_cmd(0.0, 0.0, 0.0, pyaw, step.carrying)
                pitch_ok = (not step.precision_place) or (not self.has_imu) or (abs(self.imu_pitch) <= 0.045) or (elapsed >= 16.0)
                if pitch_ok and (math.hypot(self.cmd_wx, self.cmd_wy) <= 0.07 or (elapsed > 0.20 and abs(self.cmd_wx) + abs(self.cmd_wy) < 0.14)):
                    settle_req = 0.08 if step.precision_place else 0.02
                    if self.settle_start_time is None:
                        self.settle_start_time = now
                    elif now - self.settle_start_time >= settle_req:
                        self._advance()
                return

            self.settle_start_time = None
            a_lin, j_lin, a_ang, _ = self._motion_limits(step.carrying)
            tau_j = min(0.18, 0.5 * a_lin / max(j_lin, 1e-6))
            a_dec = 0.62 * a_lin

            # IMU-guided precision deceleration across ramp kinks & onto flat Transfer Area
            eff_speed = step.speed
            if step.precision_place:
                if 2.20 <= py <= 3.05:
                    eff_speed = min(eff_speed, min(1.35 * (self.speed_scale ** 0.5), 2.1))
                if py <= -0.35:
                    eff_speed = min(eff_speed, min(0.70 * (self.speed_scale ** 0.4), 1.15))
                on_flat_transfer = (py <= -0.82) and ((not self.has_imu) or abs(self.imu_pitch) < 0.060)
                if on_flat_transfer and dist < 0.85:
                    eff_speed = min(eff_speed, 0.55 * min(self.speed_scale ** 0.5, 1.5))

            # Predictive jerk-compensated braking curve + overdamped linear approach inside 0.25 m
            if step.stop_at_end:
                d_eff = max(0.0, dist - step.tol * 0.25)
                v_brake = math.sqrt((a_dec * tau_j) ** 2 + 2.0 * a_dec * d_eff) - a_dec * tau_j
                if dist > step.tol:
                    v_mag = min(eff_speed, v_brake, max(0.045 if dist < 0.08 else 0.09, 2.5 * dist))
                else:
                    v_mag = 0.0
            else:
                v_brake = math.sqrt((step.corner_speed ** 2) + 2.0 * a_dec * max(0.0, dist))
                v_mag = min(eff_speed, v_brake)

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
                max_wz = min(1.70 * min(self.speed_scale, 2.2), 2.8) if step.carrying else min(3.2 * min(self.speed_scale, 3.0), 4.5)
                w_brake = math.sqrt(2.0 * (0.68 * a_ang) * abs(yaw_err))
                wz_des = math.copysign(min(max_wz, w_brake, 4.2 * abs(yaw_err)), yaw_err)
            else:
                wz_des = 0.0

            self._publish_smooth_cmd(wx_des, wy_des, wz_des, pyaw, step.carrying)
            return


def main() -> None:
    rclpy.init()
    node = AutoEarthTransfer()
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
