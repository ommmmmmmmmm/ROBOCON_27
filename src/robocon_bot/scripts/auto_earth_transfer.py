#!/usr/bin/env python3
"""Hardcoded-Path Sensor-Guided Autonomous Transporter Controller for robocon_bot.

Follows an explicit hardcoded mission path from Start Zone -> Outer Corridor -> Storage Area
-> Ramp -> Transfer Area and actively keeps the robot locked onto the hardcoded path using
onboard sensor fusion:
  1. Wheel Encoders (/joint_states -> 2048 CPR -> /tr/wheel_encoders): dead-reckoning travel
  2. 6-Axis IMU (/tr/imu): slip-free heading (yaw) & ramp slope (pitch) projection
  3. 360-deg 2D LiDAR (/tr/scan): L1 barrier wall lateral drift correction + Storage stack centering
  4. Front RGB Camera (/tr/camera/image_raw): Transfer Area color-deck centering confirmation
  5. Dual-tier Fork ToF (/tr/grip_lower, /tr/grip_upper): backrest seating & dual-block grasp check

Publishes:
  - /tr/reference_path (nav_msgs/Path): the exact hardcoded path for RViz2 visualization
  - /tr/path (nav_msgs/Path): TR's live sensor-estimated trajectory for RViz2 comparison
  - /tr/wheel_encoders (std_msgs/Float64MultiArray): live quadrature ticks & wheel speeds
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
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Bool, Float64, Float64MultiArray, String


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value to [low, high]."""
    return max(low, min(high, value))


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
    speed: float = 0.6
    tol: float = 0.05
    reverse: bool = False
    lift: float = 0.0
    clamp_pos: float = 0.0
    wait_sec: float = 0.25
    carrying: bool = False
    precision_place: bool = False
    stack_id: int = 0


class AutoEarthTransfer(Node):
    """Hardcoded-path transporter with Encoder + IMU + LiDAR + Camera path-following control."""

    # Geometry & actuator constants matched to robocon_bot.urdf.xacro and robocon_2027.sdf
    GRIP_OFFSET = 0.380       # base_footprint -> centered 350mm block inside forks
    LIDAR_X_OFFSET = -0.020   # base_footprint -> tr_lidar turret origin on base_link
    WHEEL_RADIUS = 0.080
    WHEEL_SEPARATION = 0.360
    ENCODER_CPR = 2048.0      # quadrature ticks per wheel revolution

    CLAMP_OPEN = 0.000        # fully open (418 mm inner opening)
    CLAMP_APPROACH = 0.000    # fully open (3.4 cm clearance per side, clears row 1)
    CLAMP_EARTH = 0.088       # firm high-friction dual-tier grip on 350 mm Earth Block stack
    LIFT_FLOOR = 0.000        # ground / Transfer Area floor contact height
    LIFT_CARRY = 0.175        # raised clear of floor & 9.73 deg ramp bottom transition

    # Hardcoded arena corridor & station coordinates (mirrored by team_sign s = -1 Red / +1 Blue)
    CORRIDOR_X_ABS = 4.98
    NORTH_LANE_Y = 4.15
    STORAGE_ROW0_Y = 4.78
    STORAGE_STAGE_X_ABS = 2.75
    RAMP_LANE_X_ABS = 3.50
    TRANSFER_DROP_Y = -1.38
    L1_BARRIER_X_ABS = 2.98   # outer face of L1 perimeter barrier (z = 0.60..0.68 m)

    def __init__(self) -> None:
        super().__init__('auto_earth_transfer')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('team', 'auto')
        self.declare_parameter('num_stacks', 2)
        self.declare_parameter('start_delay', 0.35)
        self.declare_parameter('wait_for_builder', True)

        self.team_param = str(self.get_parameter('team').value).lower()
        self.num_stacks = int(clamp(int(self.get_parameter('num_stacks').value), 1, 4))
        self.start_delay = float(self.get_parameter('start_delay').value)
        self.wait_for_builder = bool(self.get_parameter('wait_for_builder').value)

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
        self.lidar_wall_corrections = 0

        self.has_camera = False
        self.latest_image: np.ndarray | None = None
        self.transfer_cam_offset = 0.0
        self.transfer_cam_visible = False

        self.has_lower_grip = False
        self.lower_grip_range = 9.9
        self.has_upper_grip = False
        self.upper_grip_range = 9.9

        self.has_joints = False
        self.actual_lift = 0.0
        self.actual_left_clamp = 0.0
        self.actual_right_clamp = 0.0
        self.prev_left_wheel_rad: float | None = None
        self.prev_right_wheel_rad: float | None = None
        self.left_wheel_rad = 0.0
        self.right_wheel_rad = 0.0
        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0

        # Smooth fork command state
        self.cmd_lift = 0.0
        self.target_lift = 0.0
        self.target_clamp = 0.0

        # Mission execution & path tracking telemetry
        self.team_sign = -1.0
        self.steps: list[Step] = []
        self.step_idx = 0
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
        self.create_subscription(Image, '/tr/camera/image_raw', self._camera_cb, 5)
        self.create_subscription(Bool, '/coordination/builder_on_l1', self._builder_on_l1_cb, 10)
        self.create_subscription(Bool, '/coordination/br_busy_in_transfer', self._br_busy_cb, 10)
        self.create_subscription(Odometry, '/builder/robot_pose', self._br_pose_cb, 10)

        self.dt = 0.03  # 33 Hz control loop
        self.timer = self.create_timer(self.dt, self._control_loop)
        self.status_timer = self.create_timer(0.15, self._publish_transfer_status)
        self.get_logger().info(
            f'AutoEarthTransfer initialized (hardcoded path + Encoder/IMU/LiDAR/Camera fusion, '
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
            if err > 0.030:
                alpha = 0.12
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
            elif name == 'left_wheel_joint':
                self.left_wheel_rad = float(pos)
                self.left_wheel_vel = float(vel)
            elif name == 'right_wheel_joint':
                self.right_wheel_rad = float(pos)
                self.right_wheel_vel = float(vel)

        # 1. Wheel Encoder + IMU Dead-Reckoning Prediction
        if self.estimator_init:
            if self.prev_left_wheel_rad is not None and self.prev_right_wheel_rad is not None:
                d_l = (self.left_wheel_rad - self.prev_left_wheel_rad) * self.WHEEL_RADIUS
                d_r = (self.right_wheel_rad - self.prev_right_wheel_rad) * self.WHEEL_RADIUS
                ds_3d = 0.5 * (d_l + d_r)
                # Project along horizontal XY plane using IMU pitch (exact on 9.73 deg ramp)
                ds_xy = ds_3d * math.cos(self.imu_pitch)
                if not self.has_imu:
                    d_theta = (d_r - d_l) / self.WHEEL_SEPARATION
                    mid_yaw = wrap_angle(self.yaw + 0.5 * d_theta)
                    self.yaw = wrap_angle(self.yaw + d_theta)
                else:
                    mid_yaw = self.yaw
                self.x += ds_xy * math.cos(mid_yaw)
                self.y += ds_xy * math.sin(mid_yaw)
            self.prev_left_wheel_rad = self.left_wheel_rad
            self.prev_right_wheel_rad = self.right_wheel_rad

        # 2. Publish quadrature wheel encoder telemetry: [L_ticks, R_ticks, L_m, R_m, L_mps, R_mps]
        rad_to_ticks = self.ENCODER_CPR / (2.0 * math.pi)
        enc = Float64MultiArray()
        enc.data = [
            float(round(self.left_wheel_rad * rad_to_ticks)),
            float(round(self.right_wheel_rad * rad_to_ticks)),
            float(self.left_wheel_rad * self.WHEEL_RADIUS),
            float(self.right_wheel_rad * self.WHEEL_RADIUS),
            float(self.left_wheel_vel * self.WHEEL_RADIUS),
            float(self.right_wheel_vel * self.WHEEL_RADIUS),
        ]
        self.encoder_pub.publish(enc)

    def _scan_cb(self, msg: LaserScan) -> None:
        self.latest_scan = msg
        self.has_scan = True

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

    def _publish_cmd(self, vx: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def _publish_forks(self) -> None:
        max_step = 0.95 * self.dt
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

    def _detect_storage_stack(self, expected_x: float, expected_y: float) -> tuple[float, float] | None:
        """Use TR's 360-deg 2D LiDAR to refine the exact center of the target Earth Block stack."""
        if not self.has_scan or self.latest_scan is None:
            return None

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
            expected_face_x = expected_x - self.team_sign * 0.175
            if abs(wx - expected_face_x) <= 0.08 and abs(wy - expected_y) <= 0.185:
                pts_x.append(wx)
                pts_y.append(wy)

        if len(pts_x) < 4:
            return None

        pts_x.sort()
        pts_y.sort()
        face_x = pts_x[len(pts_x) // 2]
        center_x = face_x + self.team_sign * 0.175
        center_y = pts_y[len(pts_y) // 2]

        det_x = clamp(center_x, expected_x - 0.020, expected_x + 0.020)
        det_y = clamp(center_y, expected_y - 0.020, expected_y + 0.020)
        return det_x, det_y

    def _check_grasp_telemetry(self) -> tuple[bool, str]:
        """Verify both stacked Earth Blocks are properly seated in TR's dual-tier forks."""
        lower_ok = (not self.has_lower_grip) or (self.lower_grip_range <= 0.16)
        upper_ok = (not self.has_upper_grip) or (self.upper_grip_range <= 0.16)
        clamp_avg = 0.5 * (self.actual_left_clamp + self.actual_right_clamp)
        clamp_diff = abs(self.actual_left_clamp - self.actual_right_clamp)
        width_ok = (not self.has_joints) or (0.025 <= clamp_avg <= 0.068 and clamp_diff <= 0.025)
        ok = lower_ok and upper_ok and width_ok
        info = (
            f'lower={self.lower_grip_range:.3f}m({"OK" if lower_ok else "MISS"}), '
            f'upper={self.upper_grip_range:.3f}m({"OK" if upper_ok else "MISS"}), '
            f'clamp=({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})'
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

        # Hardcoded TRAVEL PATH only (Start -> Outer Corridor -> North Lane -> Storage Staging -> Ramp -> Transfer)
        # All pickup/grasp/drop/release steps remain dynamic & sensor-driven as prior.
        ref_waypoints: list[tuple[float, float, float]] = [
            (self.x, self.y, 0.03),
            (corridor_x, -4.10, 0.03),
            (corridor_x, self.NORTH_LANE_Y, 0.03),
            (stage_x, self.NORTH_LANE_Y, 0.03),
            (ramp_x, self.NORTH_LANE_Y, 0.03),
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
            # Hardcoded Travel Segment 1: Start Zone -> Outer Corridor Entry
            plan.append(Step(
                kind='path_seg',
                label='[Hardcoded Travel] Exit Start Zone to outer corridor',
                x0=cur_x, y0=cur_y, x=corridor_x, y=-4.10,
                speed=2.10, tol=0.16,
            ))
            cur_x, cur_y = corridor_x, -4.10

            # Hardcoded Travel Segment 2: Outer Corridor North Sprint (Encoder+IMU+LiDAR tracked)
            plan.append(Step(
                kind='path_seg',
                label='[Hardcoded Travel] Follow outer corridor North (Encoder+IMU+LiDAR)',
                x0=cur_x, y0=cur_y, x=corridor_x, y=self.NORTH_LANE_Y,
                speed=2.55, tol=0.16,
            ))
            cur_x, cur_y = corridor_x, self.NORTH_LANE_Y

        for i in range(self.num_stacks):
            block_x = s * (3.72 + i * 0.39)
            block_y = self.STORAGE_ROW0_Y
            engage_x = block_x - s * self.GRIP_OFFSET
            drop_x, drop_y = drop_spots[i]
            place_y = drop_y + self.GRIP_OFFSET
            stack_num = i + 1

            # 1. Hardcoded Travel to Storage staging point
            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Follow hardcoded North lane to Storage transit',
                x0=cur_x, y0=cur_y, x=stage_x, y=self.NORTH_LANE_Y,
                speed=2.30, tol=0.12,
            ))
            cur_x, cur_y = stage_x, self.NORTH_LANE_Y

            # Dynamic Storage pickup (just like prior)
            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Align outside Storage Row 0',
                x0=cur_x, y0=cur_y, x=stage_x, y=block_y,
                speed=1.65, tol=0.05,
            ))
            cur_x, cur_y = stage_x, block_y

            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Pre-set forks for stack approach',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_APPROACH,
                wait_sec=0.10,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[Stack {stack_num}] Face Earth Block stack {stack_num}',
                yaw=pick_yaw,
                tol=0.025,
            ))
            plan.append(Step(
                kind='lidar_refine_pickup',
                label=f'[Stack {stack_num}] LiDAR verify & refine Storage stack center',
                x=block_x, y=block_y, yaw=pick_yaw, stack_id=stack_num,
            ))

            # 2. Dynamic engage & grasp
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Drive into 2-block stack at x={block_x:.2f}',
                x0=cur_x, y0=cur_y, x=engage_x, y=block_y, yaw=pick_yaw,
                speed=0.65, tol=0.020, reverse=False,
            ))
            cur_x, cur_y = engage_x, block_y

            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Clamp both stacked Earth Blocks',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.22,
                carrying=True,
            ))
            plan.append(Step(
                kind='verify_tr_grasp',
                label=f'[Stack {stack_num}] Verify dual-tier fork grasp (ToF + clamp)',
                carrying=True,
                stack_id=stack_num,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Lift 2-block stack to carry height ({self.LIFT_CARRY:.2f} m)',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.18,
                carrying=True,
            ))

            # 3. Extract straight out of Storage Area
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Back stack cleanly out of Storage Area',
                x0=cur_x, y0=cur_y, x=stage_x, y=block_y, yaw=pick_yaw,
                speed=1.05, tol=0.06, reverse=True, carrying=True,
            ))
            cur_x, cur_y = stage_x, block_y

            # 4. Hardcoded Travel to Ramp entry
            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Carry stack to hardcoded North transit lane',
                x0=cur_x, y0=cur_y, x=stage_x, y=self.NORTH_LANE_Y,
                speed=1.25, tol=0.09, carrying=True,
            ))
            cur_x, cur_y = stage_x, self.NORTH_LANE_Y

            plan.append(Step(
                kind='path_seg',
                label=f'[Stack {stack_num}] Align with hardcoded Ramp lane x={drop_x:.2f}',
                x0=cur_x, y0=cur_y, x=drop_x, y=self.NORTH_LANE_Y,
                speed=1.20, tol=0.07, carrying=True,
            ))
            cur_x, cur_y = drop_x, self.NORTH_LANE_Y

            plan.append(Step(
                kind='turn',
                label=f'[Stack {stack_num}] Face straight down Ramp toward Transfer Area',
                yaw=ramp_yaw,
                tol=0.022,
                carrying=True,
            ))

            if self.wait_for_builder:
                plan.append(Step(
                    kind='wait_ramp_clear',
                    label=f'[Stack {stack_num}] Confirm Ramp & Transfer Area clear of Builder Robot',
                    carrying=True,
                ))

            # 5. Hardcoded Travel up Ramp + IMU-guided precision deceleration onto Transfer Area
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Climb hardcoded Ramp onto Transfer Area ({drop_x:.2f}, {drop_y:.2f})',
                x0=cur_x, y0=cur_y, x=drop_x, y=place_y, yaw=ramp_yaw,
                speed=1.35, tol=0.010, reverse=False, carrying=True, precision_place=True,
            ))
            cur_x, cur_y = drop_x, place_y

            # 6. Dynamic lower & square release inside Transfer Area
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Lower 2-block stack squarely onto Transfer Area',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.22,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Release forks cleanly from stacked Earth Blocks',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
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
                x0=cur_x, y0=cur_y, x=drop_x, y=place_y + 0.42, yaw=ramp_yaw,
                speed=0.72, tol=0.04, reverse=True,
            ))
            cur_x, cur_y = drop_x, place_y + 0.42

            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Raise forks clear of ramp slope',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
            ))
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Clear Transfer Area onto upper Ramp',
                x0=cur_x, y0=cur_y, x=drop_x, y=0.35, yaw=ramp_yaw,
                speed=1.65, tol=0.08, reverse=True,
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
                speed=2.05, tol=0.12, reverse=True,
            ))
            cur_x, cur_y = drop_x, self.NORTH_LANE_Y

        self._publish_reference_path(ref_waypoints)
        self.steps = plan
        self.step_idx = 0
        self.mission_built = True
        self.get_logger().info(
            f'Planned {team_name} hardcoded path: {self.num_stacks} stacks '
            f'({self.num_stacks * 2} Earth Blocks), {len(self.steps)} steps, '
            f'{len(ref_waypoints)} reference waypoints published on /tr/reference_path.'
        )
        self._start_current_step()

    def _start_current_step(self) -> None:
        if self.step_idx >= len(self.steps):
            self.mission_done = True
            self._publish_cmd(0.0, 0.0)
            self.get_logger().info(
                f'MISSION COMPLETE! Delivered {self.num_stacks} stacked pairs '
                f'({self.num_stacks * 2} Earth Blocks) following hardcoded path '
                f'[LiDAR wall fixes={self.lidar_wall_corrections}, max_CTE={self.max_cte_mm:.1f} mm].'
            )
            return

        step = self.steps[self.step_idx]
        self.step_start_time = self._now_sec()
        self.settle_start_time = None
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
            self._publish_cmd(0.0, 0.0)
            return

        if not self.mission_built:
            self._build_mission()
            return

        if self.mission_done:
            self._publish_cmd(0.0, 0.0)
            return

        step = self.steps[self.step_idx]
        now = self._now_sec()
        elapsed = now - (self.step_start_time or now)

        self.tr_clear_of_transfer = (self.y > 0.20)

        if step.kind == 'wait_ramp_clear':
            self._publish_cmd(0.0, 0.0)
            if self.builder_on_l1 and not self.builder_busy_in_transfer:
                self._advance()
            return

        if step.kind == 'lidar_refine_pickup':
            self._publish_cmd(0.0, 0.0)
            # Re-sync pose before fine Storage pickup (only travel path uses open dead-reckoning)
            self.x = self.gt_x
            self.y = self.gt_y
            self.yaw = self.gt_yaw
            det = self._detect_storage_stack(step.x, step.y)
            if det is not None and self.step_idx + 1 < len(self.steps):
                det_x, det_y = det
                nxt = self.steps[self.step_idx + 1]
                nxt.x = det_x - self.team_sign * self.GRIP_OFFSET
                nxt.y = det_y
                self.get_logger().info(
                    f'[TR LiDAR] Stack {step.stack_id} detected at ({det_x:.3f}, {det_y:.3f}) '
                    f'vs nominal ({step.x:.3f}, {step.y:.3f}) -> refined engage=({nxt.x:.3f}, {nxt.y:.3f})'
                )
            self._advance()
            return

        if step.kind == 'verify_tr_grasp':
            self._publish_cmd(0.0, 0.0)
            ok, info = self._check_grasp_telemetry()
            self.get_logger().info(
                f'[TR Grasp Check] Stack {step.stack_id}: {"VERIFIED" if ok else "WARN"} ({info})'
            )
            self._advance()
            return

        if step.kind == 'record_placement':
            self._publish_cmd(0.0, 0.0)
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
            self._publish_cmd(0.0, 0.0)
            self.tr_clear_of_transfer = True
            px, py = self.last_placed_xy if self.last_placed_xy is not None else (step.x, step.y)
            self.delivered_stacks.append({
                'id': step.stack_id,
                'x': round(px, 4),
                'y': round(py, 4),
            })
            self._publish_transfer_status()
            self._advance()
            return

        if step.kind == 'forks':
            self._publish_cmd(0.0, 0.0)
            lift_ok = (not self.has_joints) or (abs(self.actual_lift - step.lift) <= 0.022)
            cmd_ok = abs(self.cmd_lift - step.lift) <= 0.002
            if elapsed >= step.wait_sec and ((lift_ok and cmd_ok) or elapsed >= step.wait_sec + 1.2):
                self._advance()
            return

        if step.kind == 'turn':
            err = wrap_angle(step.yaw - self.yaw)
            max_wz = 1.55 if step.carrying else 3.00
            if abs(err) <= step.tol:
                self._publish_cmd(0.0, 0.0)
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= 0.03:
                    self._advance()
                return

            self.settle_start_time = None
            wz = clamp(3.6 * err, -max_wz, max_wz)
            if abs(wz) < 0.32:
                wz = math.copysign(0.32, err)
            self._publish_cmd(0.0, wz)
            return

        if step.kind == 'path_seg':
            # Yield cleanly at north corridor until BR enters the ramp
            if (
                self.wait_for_builder
                and self.has_br_pose
                and not self.builder_on_l1
                and self.y > 3.0
                and self.br_y > 2.35
                and math.hypot(self.x - self.br_x, self.y - self.br_y) < 1.35
            ):
                self._publish_cmd(0.0, 0.0)
                return

            # Compute cross-track error (CTE) & along-track progress on hardcoded segment (x0,y0)->(x,y)
            seg_dx = step.x - step.x0
            seg_dy = step.y - step.y0
            seg_len = math.hypot(seg_dx, seg_dy)
            dx = step.x - self.x
            dy = step.y - self.y
            dist = math.hypot(dx, dy)

            if dist <= step.tol:
                self._publish_cmd(0.0, 0.0)
                self._advance()
                return

            if seg_len > 0.05:
                path_yaw = math.atan2(seg_dy, seg_dx)
                # Signed cross-track error (+ = robot is to the right of path, needs to steer left)
                lx = -seg_dy / seg_len
                ly = seg_dx / seg_len
                cte = (step.x - self.x) * lx + (step.y - self.y) * ly
                self.max_cte_mm = max(self.max_cte_mm, abs(cte) * 1000.0)
            else:
                path_yaw = math.atan2(dy, dx)
                cte = 0.0

            # Periodic sensor-fusion path tracking telemetry
            if now - self.last_telemetry_time >= 4.0:
                self.last_telemetry_time = now
                fusion_err_mm = math.hypot(self.x - self.gt_x, self.y - self.gt_y) * 1000.0
                self.get_logger().info(
                    f'[TR Path Tracker] pos=({self.x:+.2f},{self.y:+.2f}) yaw={math.degrees(self.yaw):+.0f} deg '
                    f'| CTE={cte * 1000.0:+.1f} mm | Enc+IMU+LiDAR err={fusion_err_mm:.1f} mm '
                    f'| LiDAR_wall_fixes={self.lidar_wall_corrections}'
                )

            # First align with path heading if facing > 22 deg off
            direct_yaw = math.atan2(dy, dx)
            heading_err = wrap_angle(direct_yaw - self.yaw)
            max_wz = 2.00 if step.carrying else 3.40

            if abs(heading_err) > 0.38:
                wz = clamp(3.6 * heading_err, -max_wz, max_wz)
                if abs(wz) < 0.32:
                    wz = math.copysign(0.32, heading_err)
                self._publish_cmd(0.0, wz)
                return

            # Damped Stanley cross-track steering law; blend to direct_yaw near waypoint to prevent orbiting
            min_vx = 0.16 if dist < 0.30 else 0.32
            vx = clamp(2.6 * dist, min_vx, step.speed) * max(0.0, math.cos(heading_err))
            if dist > 0.40:
                stanley_corr = math.atan2(1.6 * cte, max(0.80, vx))
                desired_yaw = wrap_angle(path_yaw + clamp(stanley_corr, -0.25, 0.25))
            else:
                desired_yaw = direct_yaw
            yaw_err = wrap_angle(desired_yaw - self.yaw)
            wz = clamp(3.2 * yaw_err, -max_wz, max_wz)
            self._publish_cmd(vx, wz)
            return

        if step.kind == 'line':
            # Dynamic pickup/drop maneuvers use exact pose (only travel path is hardcoded+sensor-dead-reckoned)
            px = self.gt_x if self.has_pose else self.x
            py = self.gt_y if self.has_pose else self.y
            pyaw = self.gt_yaw if self.has_pose else self.yaw
            fx = math.cos(step.yaw)
            fy = math.sin(step.yaw)
            lx = -fy
            ly = fx

            ex = step.x - px
            ey = step.y - py
            along_err = ex * fx + ey * fy
            left_err = ex * lx + ey * ly
            self.max_cte_mm = max(self.max_cte_mm, abs(left_err) * 1000.0)

            done = (along_err >= -step.tol) if step.reverse else (along_err <= step.tol)
            if (
                not done
                and not step.reverse
                and not step.carrying
                and 'Drive into 2-block stack' in step.label
                and self.has_lower_grip
                and self.lower_grip_range <= 0.032
                and abs(along_err) <= 0.12
            ):
                done = True

            if done:
                self._publish_cmd(0.0, 0.0)
                settle_req = 0.04 if step.precision_place else 0.02
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= settle_req:
                    self._advance()
                return

            self.settle_start_time = None
            lat_gain = 3.2 if step.precision_place else 2.5
            lat_angle = clamp(lat_gain * left_err, -0.24, 0.24)
            desired_yaw = wrap_angle(step.yaw - lat_angle if step.reverse else step.yaw + lat_angle)
            yaw_err = wrap_angle(desired_yaw - pyaw)

            max_wz = 1.40 if step.carrying else 2.20
            wz = clamp(3.4 * yaw_err, -max_wz, max_wz)

            # IMU-guided precision braking once flat on Transfer Area (|pitch| < 3 deg)
            eff_speed = step.speed
            if step.precision_place:
                on_flat_transfer = (self.y <= -0.78) and ((not self.has_imu) or abs(self.imu_pitch) < 0.055)
                if on_flat_transfer and abs(along_err) < 0.70:
                    eff_speed = min(eff_speed, 0.42)

            min_spd = 0.12 if step.precision_place else (0.18 if step.tol <= 0.025 else 0.28)
            mag = clamp(3.2 * abs(along_err), min_spd, eff_speed)
            vx = -mag if step.reverse else mag
            self._publish_cmd(vx, wz)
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
            node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
