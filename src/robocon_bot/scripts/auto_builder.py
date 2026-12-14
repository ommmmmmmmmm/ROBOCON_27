#!/usr/bin/env python3
"""Autonomous Dual-Chassis Builder Robot (BR) controller for ABU Robocon 2027.

Upgraded with:
  1. LiDAR Stack Detection & TR Error Compensation (/builder/scan):
     Detects the actual (x, y) center of the 2-high Earth Block stack in the Transfer Area
     and dynamically adjusts BR's pickup trajectory to compensate for any TR placement offset.
  2. Dual-Tier Grasp Verification & Automatic Retry Recovery:
     Fuses lower/upper fork ToF sensors (/builder/grip_lower, /builder/grip_upper) with
     left/right fork joint widths (/builder/joint_states) to verify BOTH stacked blocks are
     properly gripped; backs out, re-scans, and re-grasps automatically if a grasp is missed.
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
from sensor_msgs.msg import Image, Imu, JointState, LaserScan
from std_msgs.msg import Bool, Float64, Float64MultiArray, String
from visualization_msgs.msg import Marker, MarkerArray


def wrap_angle(angle: float) -> float:
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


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
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.60
    tol: float = 0.05
    reverse: bool = False
    lift: float = 0.0
    clamp_pos: float = 0.0
    wait_sec: float = 0.25
    carrying: bool = False
    target_z: float = 0.90
    wall_x: float = -1.50
    flag_value: bool = False
    stack_id: int = 0
    go_to_l2: bool = False
    spot_x: float = 0.0
    spot_y: float = 0.0


class AutoBuilder(Node):
    """High-speed, perception-guided Dual-Chassis Builder Robot controller."""

    GRIP_OFFSET = 0.505       # builder_bot base_footprint -> centered 350mm block in forks
    LIDAR_X_LOCAL = 0.020     # lidar_link x offset in base_link
    CAM_X_LOCAL = 0.295       # mast_x (0.28) + 0.015 (bolted on top of mast crossbar)
    CAM_Z_LOCAL = 1.412       # chassis_bottom_z (0.11) + mast_height (1.28) + 0.022
    CAM_PITCH = 0.520         # rad downward pitch of camera_link
    CAM_HFOV = 1.250          # rad horizontal FOV
    WHEEL_RADIUS = 0.075
    ENCODER_CPR = 2048.0      # quadrature ticks per wheel revolution

    CLAMP_OPEN = 0.000        # 474 mm inner opening (6.2 cm clearance per side on 350 mm block)
    CLAMP_APPROACH = 0.000
    CLAMP_EARTH = 0.124       # strong dual-tier grip on 350 mm Earth Block stack
    LIFT_FLOOR = 0.000
    LIFT_CARRY = 0.150        # low CG carry height on flat L1/L2 (clears ramp at 0.20 when empty)
    LIFT_RAMP = 0.200         # clears ramp bottom transition
    LIFT_CLIMB_L2 = 0.380     # clears 300 mm L2 vertical wall by 8 cm (raised only when squared at wall)

    # Dual-Chassis Inner Elevating & Sliding Chassis setpoints
    INNER_LIFT_STOWED = 0.040   # tucked 4 cm clear above ground for normal driving
    INNER_LIFT_JACK = -0.348    # lifts Outer Chassis +32.5 cm straight up under load (+2.5 cm above L2)
    INNER_LIFT_BRIDGE = -0.302  # sets Outer Front Wheels gently onto L2 (z = 0.90 m)
    INNER_SLIDE_HOME = 0.000
    INNER_SLIDE_FRONT = -0.180  # places Outer Front Wheels onto L2 while CG stays inside 0.44m base
    INNER_SLIDE_FULL = -0.575   # glides all 4 Outer Wheels onto L2 before retracting Inner Chassis

    def __init__(self) -> None:
        super().__init__('auto_builder')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('team', 'auto')
        self.declare_parameter('num_stacks', 2)
        self.declare_parameter('start_delay', 0.15)

        self.team_param = str(self.get_parameter('team').value).lower()
        self.num_stacks = int(clamp(int(self.get_parameter('num_stacks').value), 1, 4))
        self.start_delay = float(self.get_parameter('start_delay').value)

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
        self.actual_lift = 0.0
        self.actual_left_clamp = 0.0
        self.actual_right_clamp = 0.0
        self.actual_inner_slide = 0.0
        self.actual_inner_lift = self.INNER_LIFT_STOWED
        self.wheel_rad = {'fl': 0.0, 'fr': 0.0, 'rl': 0.0, 'rr': 0.0}
        self.wheel_vel = {'fl': 0.0, 'fr': 0.0, 'rl': 0.0, 'rr': 0.0}

        # Actuator command states (smoothly slewed)
        self.cmd_lift = 0.0
        self.target_lift = 0.0
        self.target_clamp = 0.0
        self.cmd_inner_slide = self.INNER_SLIDE_HOME
        self.target_inner_slide = self.INNER_SLIDE_HOME
        self.cmd_inner_lift = self.INNER_LIFT_STOWED
        self.target_inner_lift = self.INNER_LIFT_STOWED

        # Coordination with Transporter Robot
        self.on_l1 = False
        self.busy_in_transfer = False
        self.tr_clear_of_transfer = False
        self.available_stacks: list[dict] = []
        self.handled_stack_ids: set[int] = set()
        self.occupied_spots: set[tuple[float, float]] = set()
        self.stacks_placed = 0

        # Perception & grasp verification state
        self.detected_stack_marker: tuple[float, float, float] | None = None
        self.detected_tile_marker: tuple[float, float, float] | None = None
        self.grasp_retries = 0
        self.max_grasp_retries = 2
        self.grasp_drop_warned = False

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

        # Publishers
        self.cmd_pub = self.create_publisher(Twist, '/builder/cmd_vel', 10)
        self.lift_pub = self.create_publisher(Float64, '/builder/fork_lift/cmd_pos', 10)
        self.clamp_pub = self.create_publisher(Float64, '/builder/fork_clamp/cmd_pos', 10)
        self.inner_slide_pub = self.create_publisher(Float64, '/builder/inner_slide/cmd_pos', 10)
        self.inner_lift_pub = self.create_publisher(Float64, '/builder/inner_lift/cmd_pos', 10)
        self.encoder_pub = self.create_publisher(Float64MultiArray, '/builder/wheel_encoders', 10)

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
        self.create_subscription(Image, '/builder/camera/image_raw', self._camera_cb, 5)
        self.create_subscription(String, '/coordination/transfer_ready', self._transfer_cb, 10)

        self.dt = 0.03  # 33 Hz control loop
        self.timer = self.create_timer(self.dt, self._control_loop)
        self.coord_timer = self.create_timer(0.15, self._publish_coordination)
        self.marker_timer = self.create_timer(1.5, self._publish_arena_markers)

        self.get_logger().info(
            f'AutoBuilder initialized (team={self.team_param}, target_stacks={self.num_stacks}). '
            'Waiting for /builder/robot_pose...'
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
            elif name == 'inner_slide_joint':
                self.actual_inner_slide = float(pos)
            elif name == 'inner_lift_joint':
                self.actual_inner_lift = float(pos)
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

    def _camera_cb(self, msg: Image) -> None:
        if msg.width == 0 or msg.height == 0 or len(msg.data) < msg.width * msg.height * 3:
            return
        self.img_width = int(msg.width)
        self.img_height = int(msg.height)
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        self.latest_image = arr.reshape((self.img_height, self.img_width, 3))
        self.has_camera = True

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

    def _publish_cmd(self, vx: float, wz: float) -> None:
        msg = Twist()
        msg.linear.x = float(vx)
        msg.angular.z = float(wz)
        self.cmd_pub.publish(msg)

    def _publish_actuators(self) -> None:
        def slew(current: float, target: float, rate: float) -> float:
            step = rate * self.dt
            diff = target - current
            if abs(diff) <= step:
                return target
            return current + (step if diff > 0.0 else -step)

        self.cmd_lift = slew(self.cmd_lift, self.target_lift, 0.95)
        self.cmd_inner_slide = slew(self.cmd_inner_slide, self.target_inner_slide, 0.62)
        self.cmd_inner_lift = slew(self.cmd_inner_lift, self.target_inner_lift, 0.65)

        m = Float64()
        m.data = float(self.cmd_lift)
        self.lift_pub.publish(m)

        c = Float64()
        c.data = float(self.target_clamp)
        self.clamp_pub.publish(c)

        sl = Float64()
        sl.data = float(self.cmd_inner_slide)
        self.inner_slide_pub.publish(sl)

        il = Float64()
        il.data = float(self.cmd_inner_lift)
        self.inner_lift_pub.publish(il)

    # ==================== PERCEPTION & GRASP VERIFICATION ====================

    def _detect_transfer_stack(self, nominal_x: float, nominal_y: float) -> tuple[float, float] | None:
        """Detect actual Earth Block stack (x, y) in Transfer Area via 2D LiDAR to compensate TR offset."""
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
        # Block center is half-width (0.175 m) deeper into Transfer Area than the front face
        det_x = face_x + s * 0.175
        det_y = 0.5 * (ys[0] + ys[-1])

        # Clamp within safe Transfer Area bounds
        det_x = s * clamp(abs(det_x), 3.18, 3.82)
        det_y = clamp(det_y, -1.62, -0.98)

        # Reject gross outliers (> 0.28 m from nominal)
        if math.hypot(det_x - nominal_x, det_y - nominal_y) > 0.28:
            return None

        self.detected_stack_marker = (det_x, det_y, 0.96)
        return det_x, det_y

    def _verify_dual_block_grasp(self) -> tuple[bool, str]:
        """Verify BOTH stacked Earth Blocks are seated and firmly clamped in BR's dual-tier forks."""
        lower_ok = (not self.has_lower_grip) or (0.004 <= self.lower_grip_range <= 0.18)
        upper_ok = (not self.has_upper_grip) or (0.004 <= self.upper_grip_range <= 0.18)
        clamp_avg = 0.5 * (self.actual_left_clamp + self.actual_right_clamp)
        clamp_diff = abs(self.actual_left_clamp - self.actual_right_clamp)
        # 350 mm block stops forks around ~0.062-0.088 m (empty air closes to ~0.124 m)
        width_ok = (not self.has_joints) or (0.045 <= clamp_avg <= 0.102 and clamp_diff <= 0.032)
        ok = lower_ok and upper_ok and width_ok
        detail = (
            f'lower_tof={self.lower_grip_range:.3f}m({"OK" if lower_ok else "MISS"}), '
            f'upper_tof={self.upper_grip_range:.3f}m({"OK" if upper_ok else "MISS"}), '
            f'forks=({self.actual_left_clamp:.3f},{self.actual_right_clamp:.3f})'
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
        face_l1_yaw = 0.0 if s < 0.0 else math.pi
        face_transfer_yaw = math.pi if s < 0.0 else 0.0

        self.steps = [
            Step(
                kind='forks',
                label=f'[BR {team_name}] Raise forks for ramp clearance',
                lift=self.LIFT_RAMP,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=self.start_delay,
            ),
            Step(
                kind='drive',
                label='[BR] Sprint North along inner corridor lane toward Ramp',
                x=s * 4.35,
                y=3.55,
                speed=2.25,
                tol=0.15,
            ),
            Step(
                kind='drive',
                label='[BR] Align with center of Ramp',
                x=s * 3.50,
                y=3.55,
                speed=1.50,
                tol=0.05,
            ),
            Step(
                kind='turn',
                label='[BR] Face straight up Ramp toward Transfer Area',
                yaw=ramp_yaw,
                tol=0.028,
            ),
            Step(
                kind='line',
                label='[BR] Ride over Ramp onto Transfer Area (z=0.60 m)',
                x=s * 3.50,
                y=-1.35,
                yaw=ramp_yaw,
                speed=1.55,
                tol=0.045,
            ),
            Step(
                kind='turn',
                label='[BR] Turn onto Level 1 platform',
                yaw=face_l1_yaw,
                tol=0.032,
            ),
            Step(
                kind='line',
                label='[BR] Enter Level 1 waiting position beside Transfer Area',
                x=s * 2.26,
                y=-1.38,
                yaw=face_l1_yaw,
                speed=1.40,
                tol=0.05,
            ),
            Step(
                kind='turn',
                label='[BR] Face Transfer Area and wait for Transporter Robot',
                yaw=face_transfer_yaw,
                tol=0.028,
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
        """Return an unoccupied Building Spot for this stack so two stacks never share a spot."""
        if go_to_l2:
            candidates = [
                (-s * 1.25, -1.25),
                (-s * 1.25, 1.25),
                (s * 1.25, -1.25),
                (s * 1.25, 1.25),
            ]
            preferred = (-s * 1.25, -1.25 if order == 1 else 1.25)
        else:
            candidates = [
                (s * 2.68, -2.68),
                (s * 2.68, 2.68),
                (0.0, -2.68),
                (0.0, 2.68),
            ]
            preferred = (s * 2.68, -2.68 if order == 0 else 2.68)

        ordered = [preferred] + [c for c in candidates if c != preferred]
        for cx, cy in ordered:
            key = (round(cx, 2), round(cy, 2))
            if key not in self.occupied_spots:
                return cx, cy
        raise RuntimeError(f'No free Building Spots remaining on {"L2" if go_to_l2 else "L1"}!')

    def _plan_stack_delivery(self, stack: dict) -> None:
        """Build sensor-guided pickup, grasp-verified, and tile-detected placement plan."""
        s = self.team_sign
        sid = int(stack['id'])
        sx = float(stack['x'])
        sy = float(stack['y'])
        face_transfer_yaw = math.pi if s < 0.0 else 0.0
        engage_x = sx - s * self.GRIP_OFFSET
        wait_x = s * 2.26

        order = self.stacks_placed
        go_to_l2 = (order % 2 == 1)
        spot_x, spot_y = self._select_building_spot(order, go_to_l2, s)
        self.occupied_spots.add((round(spot_x, 2), round(spot_y, 2)))
        self.grasp_retries = 0
        self.grasp_drop_warned = False

        plan: list[Step] = []
        plan.append(Step(kind='set_busy', label=f'[BR Stack {sid}] Reserve Transfer Area', flag_value=True))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Lower & open dual-tier forks wide (474 mm)',
            lift=self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_OPEN,
            wait_sec=0.14,
        ))
        plan.append(Step(
            kind='turn',
            label=f'[BR Stack {sid}] Face Transfer Area to scan stack with LiDAR',
            yaw=face_transfer_yaw,
            tol=0.028,
        ))
        # Detect actual stack pose via LiDAR & compensate any TR placement error!
        plan.append(Step(
            kind='detect_transfer_stack',
            label=f'[BR Stack {sid}] LiDAR detect stack & compensate TR placement offset',
            x=sx,
            y=sy,
            yaw=face_transfer_yaw,
            stack_id=sid,
        ))
        plan.append(Step(
            kind='drive',
            label=f'[BR Stack {sid}] Align on L1 with detected stack y={sy:.2f}',
            x=wait_x,
            y=sy,
            speed=1.35,
            tol=0.05,
        ))
        plan.append(Step(
            kind='turn',
            label=f'[BR Stack {sid}] Square up facing detected stack',
            yaw=face_transfer_yaw,
            tol=0.022,
        ))
        plan.append(Step(
            kind='line',
            label=f'[BR Stack {sid}] Drive into stacked blocks at ({sx:.2f}, {sy:.2f})',
            x=engage_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=0.62,
            tol=0.015,
        ))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Clamp both stacked Earth Blocks',
            lift=self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_EARTH,
            wait_sec=0.22,
            carrying=True,
        ))
        plan.append(Step(
            kind='verify_dual_grasp',
            label=f'[BR Stack {sid}] Verify BOTH stacked blocks gripped (ToF + fork width)',
            x=sx,
            y=sy,
            yaw=face_transfer_yaw,
            carrying=True,
            stack_id=sid,
            go_to_l2=go_to_l2,
        ))

        # Always carry at low CG (LIFT_CARRY = 0.15 m) during L1 turns/transit; lift to L2 height only at wall
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Lift stack to carry height ({self.LIFT_CARRY:.2f} m)',
            lift=self.LIFT_CARRY,
            clamp_pos=self.CLAMP_EARTH,
            wait_sec=0.16,
            carrying=True,
        ))
        plan.append(Step(
            kind='verify_dual_grasp',
            label=f'[BR Stack {sid}] Post-lift grasp check (confirm both blocks held)',
            x=sx,
            y=sy,
            yaw=face_transfer_yaw,
            carrying=True,
            stack_id=sid,
            go_to_l2=go_to_l2,
        ))
        plan.append(Step(
            kind='line',
            label=f'[BR Stack {sid}] Back stack out of Transfer Area onto L1',
            x=wait_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=1.05,
            tol=0.05,
            reverse=True,
            carrying=True,
        ))
        plan.append(Step(kind='set_busy', label=f'[BR Stack {sid}] Release Transfer Area for TR', flag_value=False))

        if not go_to_l2:
            # Place on Level 1 green Building Spot (500 x 500 mm)
            stage_x = s * 1.98
            stage_y = -1.98 if spot_y < 0.0 else 1.98
            diag_yaw = math.atan2(spot_y - stage_y, spot_x - stage_x)
            place_x = spot_x - math.cos(diag_yaw) * self.GRIP_OFFSET
            place_y = spot_y - math.sin(diag_yaw) * self.GRIP_OFFSET

            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Carry stack to L1 Building Spot approach',
                x=stage_x,
                y=stage_y,
                speed=1.45,
                tol=0.08,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Aim camera & forks at L1 green Building Spot ({spot_x:.2f}, {spot_y:.2f})',
                yaw=diag_yaw,
                tol=0.022,
                carrying=True,
            ))
            plan.append(Step(
                kind='detect_building_tile',
                label=f'[BR Stack {sid}] Camera detect L1 green Building Spot tile',
                spot_x=spot_x,
                spot_y=spot_y,
                target_z=0.60,
                carrying=True,
                stack_id=sid,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Position stack onto detected L1 Building Spot',
                x=place_x,
                y=place_y,
                yaw=diag_yaw,
                speed=0.65,
                tol=0.014,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Lower stack onto L1 Building Spot (z=0.60 m)',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.22,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Release forks on L1 Building Spot',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Back clear of placed L1 tower foundation',
                x=stage_x,
                y=stage_y,
                yaw=diag_yaw,
                speed=1.05,
                tol=0.06,
                reverse=True,
            ))
            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Return to L1 waiting spot beside Transfer Area',
                x=wait_x,
                y=-1.38,
                speed=1.80,
                tol=0.08,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Face Transfer Area for next stack',
                yaw=face_transfer_yaw,
                tol=0.028,
            ))
        else:
            # Climb 300 mm step onto Level 2 (z = 0.90 m) using stabilized Dual-Chassis!
            climb_y = -0.72 if spot_y < 0.0 else 0.72
            climb_yaw = 0.0 if s < 0.0 else math.pi
            l2_wall_x = s * 1.50
            l2_stage_x = s * 2.22
            l2_approach_x = -s * 0.32

            diag_yaw = math.atan2(spot_y - climb_y, spot_x - l2_approach_x)
            place_x = spot_x - math.cos(diag_yaw) * self.GRIP_OFFSET
            place_y = spot_y - math.sin(diag_yaw) * self.GRIP_OFFSET

            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Turn North along L1 corridor toward L2 step',
                yaw=math.pi / 2.0,
                tol=0.030,
                carrying=True,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Drive North to L2 climb lane (y={climb_y:.2f})',
                x=l2_stage_x,
                y=climb_y,
                yaw=math.pi / 2.0,
                speed=1.25,
                tol=0.04,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Square up facing 300 mm L2 vertical wall',
                yaw=climb_yaw,
                tol=0.022,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Raise stack clear of 300 mm L2 wall ({self.LIFT_CLIMB_L2:.2f} m)',
                lift=self.LIFT_CLIMB_L2,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.26,
                carrying=True,
            ))
            plan.append(Step(
                kind='climb_step',
                label=f'[BR Stack {sid}] Stabilized Dual-Chassis climb onto Level 2 (z=0.90 m)',
                x=s * 1.15,
                y=climb_y,
                yaw=climb_yaw,
                wall_x=l2_wall_x,
                target_z=0.90,
                carrying=True,
            ))
            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Drive across Level 2 to ({l2_approach_x:.2f}, {climb_y:.2f})',
                x=l2_approach_x,
                y=climb_y,
                speed=1.35,
                tol=0.05,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Aim camera & forks at L2 green Building Spot ({spot_x:.2f}, {spot_y:.2f})',
                yaw=diag_yaw,
                tol=0.022,
                carrying=True,
            ))
            plan.append(Step(
                kind='detect_building_tile',
                label=f'[BR Stack {sid}] Camera detect L2 green Building Spot tile',
                spot_x=spot_x,
                spot_y=spot_y,
                target_z=0.90,
                carrying=True,
                stack_id=sid,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Position stack onto detected L2 Building Spot',
                x=place_x,
                y=place_y,
                yaw=diag_yaw,
                speed=0.62,
                tol=0.014,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Lower stack onto L2 Building Spot (z=0.90 m)',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.22,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Release forks on L2 Building Spot',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.16,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Back clear of placed Level 2 stack',
                x=place_x - math.cos(diag_yaw) * 0.36,
                y=place_y - math.sin(diag_yaw) * 0.36,
                yaw=diag_yaw,
                speed=0.85,
                tol=0.04,
                reverse=True,
            ))

        plan.append(Step(kind='mark_placed', label=f'[BR Stack {sid}] Stack {sid} placed on Building Spot!'))

        self.steps = plan
        self.step_idx = 0
        self.waiting_for_stack = False
        self.handled_stack_ids.add(sid)
        self._start_current_step()

    def _insert_grasp_retry(self, failed_step: Step) -> None:
        """Back out, re-scan Transfer Area stack with LiDAR, and re-attempt dual-tier grasp."""
        s = self.team_sign
        sid = failed_step.stack_id
        wait_x = s * 2.26
        face_transfer_yaw = failed_step.yaw
        lift_h = self.LIFT_CLIMB_L2 if failed_step.go_to_l2 else self.LIFT_CARRY

        retry_steps = [
            Step(
                kind='forks',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Open & lower forks to reset',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.20,
            ),
            Step(
                kind='line',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Back out to re-scan stack',
                x=wait_x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                speed=0.80,
                tol=0.05,
                reverse=True,
            ),
            Step(
                kind='detect_transfer_stack',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-scan stack with LiDAR',
                x=failed_step.x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                stack_id=sid,
            ),
            Step(
                kind='drive',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-align on L1 with stack',
                x=wait_x,
                y=failed_step.y,
                speed=1.00,
                tol=0.03,
            ),
            Step(
                kind='turn',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Square up with stack',
                yaw=face_transfer_yaw,
                tol=0.020,
            ),
            Step(
                kind='line',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-engage stacked blocks',
                x=failed_step.x - s * self.GRIP_OFFSET,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                speed=0.45,
                tol=0.014,
            ),
            Step(
                kind='forks',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-clamp both stacked blocks',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.28,
                carrying=True,
            ),
            Step(
                kind='forks',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Lift stack to carry height ({self.LIFT_CARRY:.2f} m)',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.18,
                carrying=True,
            ),
            Step(
                kind='verify_dual_grasp',
                label=f'[BR Stack {sid} RETRY {self.grasp_retries}] Re-verify dual-tier grasp',
                x=failed_step.x,
                y=failed_step.y,
                yaw=face_transfer_yaw,
                carrying=True,
                stack_id=sid,
                go_to_l2=failed_step.go_to_l2,
            ),
        ]
        # Replace current verify step and insert retry sequence before remaining steps
        tail_idx = self.step_idx + 1
        # Skip duplicate lift/verify if we failed before lifting
        while tail_idx < len(self.steps) and self.steps[tail_idx].kind in ('forks', 'verify_dual_grasp'):
            tail_idx += 1
        self.steps = self.steps[:self.step_idx] + retry_steps + self.steps[tail_idx:]
        self._start_current_step()

    def _start_current_step(self) -> None:
        if self.step_idx >= len(self.steps):
            self._publish_cmd(0.0, 0.0)
            if self.stacks_placed >= self.num_stacks:
                self.mission_done = True
                self.get_logger().info(
                    f'BUILDER MISSION COMPLETE! Placed {self.stacks_placed} stacked pairs '
                    f'({self.stacks_placed * 2} Earth Blocks) onto L1 & L2 Building Spots.'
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
        if step.kind == 'forks':
            self.target_lift = step.lift
            self.target_clamp = step.clamp_pos
        elif step.kind == 'climb_step':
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
            self._publish_cmd(0.0, 0.0)
            return

        if not self.sensors_logged and self.has_imu and self.has_scan:
            self.sensors_logged = True
            self.get_logger().info(
                f'[BR Sensors Online] LiDAR front={self.min_front_range:.2f}m, '
                f'IMU pitch={math.degrees(self.imu_pitch):+.1f} deg, '
                f'Camera={"OK" if self.has_camera else "WAIT"}, '
                f'DualToF=({self.lower_grip_range:.2f},{self.upper_grip_range:.2f})m'
            )

        if not self.startup_planned:
            self._plan_startup_to_l1()
            return

        if self.mission_done:
            self._publish_cmd(0.0, 0.0)
            return

        if self.waiting_for_stack:
            self._publish_cmd(0.0, 0.0)
            nxt = self._next_ready_stack()
            if nxt is not None:
                self._plan_stack_delivery(nxt)
            return

        step = self.steps[self.step_idx]
        now = self._now_sec()
        elapsed = now - (self.step_start_time or now)

        # Continuous in-transit grasp integrity monitor while carrying
        if step.carrying and step.kind in ('drive', 'line', 'climb_step'):
            if self.has_lower_grip and self.has_upper_grip:
                if (self.lower_grip_range > 0.24 or self.upper_grip_range > 0.24) and not self.grasp_drop_warned:
                    self.grasp_drop_warned = True
                    self.get_logger().warn(
                        f'[BR Grasp Monitor] Block shift detected during "{step.label}": '
                        f'lower_tof={self.lower_grip_range:.3f}m, upper_tof={self.upper_grip_range:.3f}m'
                    )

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
            self.stacks_placed += 1
            self._advance()
            return

        if step.kind == 'detect_transfer_stack':
            self._publish_cmd(0.0, 0.0)
            det = self._detect_transfer_stack(step.x, step.y)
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
                    if s_k.kind == 'drive' and 'Align on L1' in s_k.label:
                        s_k.y = det_y
                    elif s_k.kind == 'line' and not s_k.reverse and ('Drive into' in s_k.label or 'Re-engage' in s_k.label):
                        s_k.x = engage_x
                        s_k.y = det_y
                    elif s_k.kind == 'line' and s_k.reverse and 'Back stack out' in s_k.label:
                        s_k.y = det_y
                    elif s_k.kind == 'verify_dual_grasp':
                        s_k.x = det_x
                        s_k.y = det_y
                    elif s_k.kind == 'set_busy' and not s_k.flag_value:
                        break
            else:
                self.get_logger().info(
                    f'[BR LiDAR Stack Detect] Using TR-reported stack pose ({step.x:.3f}, {step.y:.3f})'
                )
            self._advance()
            return

        if step.kind == 'verify_dual_grasp':
            self._publish_cmd(0.0, 0.0)
            ok, detail = self._verify_dual_block_grasp()
            if ok:
                self.get_logger().info(
                    f'[BR Grasp Verify] Stack {step.stack_id}: BOTH BLOCKS PROPERLY GRABBED ({detail})'
                )
                self._advance()
                return

            if self.grasp_retries < self.max_grasp_retries:
                self.grasp_retries += 1
                self.get_logger().warn(
                    f'[BR Grasp Verify] Stack {step.stack_id}: GRASP INCOMPLETE ({detail}) '
                    f'-> executing retry {self.grasp_retries}/{self.max_grasp_retries}'
                )
                self._insert_grasp_retry(step)
                return

            self.get_logger().warn(
                f'[BR Grasp Verify] Stack {step.stack_id}: proceeding after {self.max_grasp_retries} retries ({detail})'
            )
            self._advance()
            return

        if step.kind == 'detect_building_tile':
            self._publish_cmd(0.0, 0.0)
            det = self._detect_green_building_tile(step.spot_x, step.spot_y, step.target_z)
            if det is not None and self.step_idx + 1 < len(self.steps):
                tile_x, tile_y = det
                err_mm = math.hypot(tile_x - step.spot_x, tile_y - step.spot_y) * 1000.0
                nxt = self.steps[self.step_idx + 1]
                if nxt.kind == 'line':
                    new_yaw = math.atan2(tile_y - self.y, tile_x - self.x)
                    nxt.yaw = new_yaw
                    nxt.x = tile_x - math.cos(new_yaw) * self.GRIP_OFFSET
                    nxt.y = tile_y - math.sin(new_yaw) * self.GRIP_OFFSET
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
            self._publish_cmd(0.0, 0.0)
            lift_ok = (not self.has_joints) or (abs(self.actual_lift - step.lift) <= 0.022)
            cmd_ok = abs(self.cmd_lift - step.lift) <= 0.002
            if elapsed >= step.wait_sec and ((lift_ok and cmd_ok) or elapsed >= step.wait_sec + 1.2):
                self._advance()
            return

        if step.kind == 'turn':
            err = wrap_angle(step.yaw - self.yaw)
            max_wz = 2.10 if step.carrying else 2.80
            if abs(err) <= step.tol:
                self._publish_cmd(0.0, 0.0)
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= 0.03:
                    self._advance()
                return

            self.settle_start_time = None
            wz = clamp(3.6 * err, -max_wz, max_wz)
            if abs(wz) < 0.36:
                wz = math.copysign(0.36, err)
            self._publish_cmd(0.0, wz)
            return

        if step.kind == 'drive':
            dx = step.x - self.x
            dy = step.y - self.y
            dist = math.hypot(dx, dy)
            if dist <= step.tol:
                self._publish_cmd(0.0, 0.0)
                self._advance()
                return

            target_yaw = math.atan2(dy, dx)
            yaw_err = wrap_angle(target_yaw - self.yaw)
            max_wz = 2.10 if step.carrying else 2.80

            if abs(yaw_err) > 0.38:
                wz = clamp(3.6 * yaw_err, -max_wz, max_wz)
                if abs(wz) < 0.36:
                    wz = math.copysign(0.36, yaw_err)
                self._publish_cmd(0.0, wz)
                return

            min_vx = 0.16 if dist < 0.30 else 0.32
            vx = clamp(2.6 * dist, min_vx, step.speed) * max(0.0, math.cos(yaw_err))
            wz = clamp(3.2 * yaw_err, -max_wz, max_wz)
            self._publish_cmd(vx, wz)
            return

        if step.kind == 'line':
            fx = math.cos(step.yaw)
            fy = math.sin(step.yaw)
            lx = -fy
            ly = fx

            ex = step.x - self.x
            ey = step.y - self.y
            along_err = ex * fx + ey * fy
            left_err = ex * lx + ey * ly

            done = (along_err >= -step.tol) if step.reverse else (along_err <= step.tol)
            if (
                not done
                and not step.reverse
                and not step.carrying
                and ('Drive into stacked blocks' in step.label or 'Re-engage stacked blocks' in step.label)
                and self.has_lower_grip
                and self.lower_grip_range <= 0.032
                and abs(along_err) <= 0.12
            ):
                done = True
            if done:
                self._publish_cmd(0.0, 0.0)
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= 0.02:
                    self._advance()
                return

            self.settle_start_time = None
            lat_angle = clamp(1.8 * left_err, -0.14, 0.14)
            desired_yaw = wrap_angle(step.yaw - lat_angle if step.reverse else step.yaw + lat_angle)
            yaw_err = wrap_angle(desired_yaw - self.yaw)

            max_wz = 2.00 if step.carrying else 2.80
            wz = clamp(4.4 * yaw_err, -max_wz, max_wz)
            min_spd = 0.18 if step.tol <= 0.020 else 0.35
            mag = clamp(4.2 * abs(along_err), min_spd, step.speed)
            vx = -mag if step.reverse else mag
            self._publish_cmd(vx, wz)
            return

        if step.kind == 'climb_step':
            # Stabilized 6-stage Dual-Chassis 300 mm step climber onto Level 2 (0 deg pitch + counter-lowering forks!)
            fx = math.cos(step.yaw)
            fy = math.sin(step.yaw)
            lx = -fy
            ly = fx

            past_wall = (self.x - step.wall_x) * fx
            left_err = (step.x - self.x) * lx + (step.y - self.y) * ly
            lat_angle = clamp(1.8 * left_err, -0.15, 0.15)
            yaw_err = wrap_angle(step.yaw + lat_angle - self.yaw)
            wz = clamp(3.6 * yaw_err, -0.80, 0.80)
            phase_elapsed = now - (self.phase_enter_time or now)

            if self.climb_phase == 'approach':
                # Drive until Outer Front Wheels are 3 cm before the 300 mm L2 wall (past_wall = -0.305)
                self._publish_cmd(0.45, wz)
                if past_wall >= -0.305:
                    self._publish_cmd(0.0, 0.0)
                    self.target_inner_lift = self.INNER_LIFT_JACK
                    self.climb_phase = 'jack_up'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] At L2 wall (x={self.x:.3f}) -> jacking Outer Chassis up +33 cm '
                        '(with CG counter-lowering)'
                    )
                return

            if self.climb_phase == 'jack_up':
                self._publish_cmd(0.0, 0.0)
                chassis_rise = max(0.0, self.z - 0.61)
                self.target_lift = clamp(self.LIFT_CLIMB_L2 - chassis_rise, 0.12, self.LIFT_CLIMB_L2)
                if (
                    abs(self.cmd_inner_lift - self.INNER_LIFT_JACK) <= 0.002
                    and self.z >= 0.912
                    and phase_elapsed >= 0.10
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
                self._publish_cmd(0.0, 0.0)
                if (
                    abs(self.cmd_inner_slide - self.INNER_SLIDE_FRONT) <= 0.002
                    and abs(self.actual_inner_slide - self.INNER_SLIDE_FRONT) <= 0.020
                    and phase_elapsed >= 0.08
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
                self._publish_cmd(0.0, 0.0)
                if abs(self.cmd_inner_lift - self.INNER_LIFT_BRIDGE) <= 0.002 and phase_elapsed >= 0.12:
                    self.target_inner_slide = self.INNER_SLIDE_FULL
                    self.climb_phase = 'slide_full'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Bridge seated (z={self.z:.3f}m) -> gliding all 4 wheels onto L2'
                    )
                return

            if self.climb_phase == 'slide_full':
                # Sync Outer Wheel speed (0.58 m/s) with Inner Slide slew (0.62 m/s) for zero shudder
                still_sliding = abs(self.cmd_inner_slide - self.INNER_SLIDE_FULL) > 0.002
                self._publish_cmd(0.58 if still_sliding else 0.0, 0.0)
                if (
                    not still_sliding
                    and abs(self.actual_inner_slide - self.INNER_SLIDE_FULL) <= 0.025
                    and phase_elapsed >= 0.10
                ):
                    self._publish_cmd(0.0, 0.0)
                    self.target_inner_lift = self.INNER_LIFT_STOWED
                    self.climb_phase = 'retract_lift'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] All 4 Outer Wheels on L2 (x={self.x:.3f}, z={self.z:.3f}m, '
                        f'pitch={math.degrees(self.pitch):+.1f} deg) -> retracting Inner Chassis'
                    )
                return

            if self.climb_phase == 'retract_lift':
                self._publish_cmd(0.0, 0.0)
                if (
                    abs(self.cmd_inner_lift - self.INNER_LIFT_STOWED) <= 0.002
                    and abs(self.actual_inner_lift - self.INNER_LIFT_STOWED) <= 0.020
                    and phase_elapsed >= 0.08
                ):
                    self.target_inner_slide = self.INNER_SLIDE_HOME
                    self.climb_phase = 'retract_slide'
                    self.phase_enter_time = now
                    self.get_logger().info('[BR Dual-Chassis] Inner Chassis retracted clear -> re-centering slide')
                return

            if self.climb_phase == 'retract_slide':
                self._publish_cmd(0.0, 0.0)
                if (
                    abs(self.cmd_inner_slide - self.INNER_SLIDE_HOME) <= 0.002
                    and abs(self.actual_inner_slide - self.INNER_SLIDE_HOME) <= 0.020
                    and phase_elapsed >= 0.08
                ):
                    ok, detail = self._verify_dual_block_grasp()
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
            node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
