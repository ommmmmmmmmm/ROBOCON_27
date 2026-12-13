#!/usr/bin/env python3
"""Autonomous Dual-Chassis Builder Robot (BR) controller for ABU Robocon 2027.

Workflow:
  1. Rides up the team ramp from Start Zone 2 onto Level 1 (z = 0.60 m).
  2. Waits beside the Transfer Area until the Transporter Robot (TR) places a
     2-high stack of Earth Blocks and clears the Transfer Area.
  3. Picks up Stack 1 from the Transfer Area and places it on the Level 1
     Building Spot (spot_l1_red_front / spot_l1_blue_front, z = 0.60 m).
  4. Picks up Stack 2 from the Transfer Area, climbs the 300 mm vertical step
     onto Level 2 (z = 0.90 m) at 0-degree pitch using its 2-DOF Dual-Chassis
     (Inner Elevating & Sliding Chassis + Outer 4WD Chassis), and places the
     stack squarely on the Level 2 Building Spot (spot_l2_se / spot_l2_sw).
  5. Publishes 3D Arena & Building Spot markers (/arena_markers) and its live
     3D trajectory (/builder/path) for RViz2 alongside LiDAR, IMU, and Camera.
"""

from dataclasses import dataclass
import json
import math

from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry, Path
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu, JointState, LaserScan
from std_msgs.msg import Bool, Float64, String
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


@dataclass
class Step:
    kind: str
    label: str
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.45
    tol: float = 0.05
    reverse: bool = False
    lift: float = 0.0
    clamp_pos: float = 0.0
    wait_sec: float = 0.5
    carrying: bool = False
    target_z: float = 0.90
    wall_x: float = -1.50
    flag_value: bool = False


class AutoBuilder(Node):
    """Autonomous Dual-Chassis Builder Robot controller with level L1 + L2 climbing."""

    GRIP_OFFSET = 0.505       # builder_bot base_footprint -> centered 350mm block in forks
    CLAMP_OPEN = 0.000        # 474 mm inner opening (6.2 cm clearance per side on 350 mm block!)
    CLAMP_APPROACH = 0.000
    CLAMP_EARTH = 0.118       # firm dual-tier clamp from 0.255 m open fork position
    LIFT_FLOOR = 0.000
    LIFT_CARRY = 0.200        # clears ramp bottom transition
    LIFT_CLIMB_L2 = 0.380     # clears 300 mm L2 vertical wall by 8 cm at 0 deg pitch

    # Dual-Chassis Inner Elevating & Sliding Chassis setpoints
    INNER_LIFT_STOWED = 0.040   # tucked 4 cm clear above ground for normal driving
    INNER_LIFT_JACK = -0.350    # lifts Outer Chassis +32.5 cm straight up under load (+2.5 cm above L2)
    INNER_LIFT_BRIDGE = -0.302  # sets Outer Front Wheels gently onto L2 (z = 0.90 m)
    INNER_SLIDE_HOME = 0.000
    INNER_SLIDE_FRONT = -0.180  # places Outer Front Wheels onto L2 while CG is over Inner Chassis
    INNER_SLIDE_FULL = -0.575   # glides all 4 Outer Wheels onto L2 before retracting Inner Chassis

    def __init__(self) -> None:
        super().__init__('auto_builder')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('team', 'auto')
        self.declare_parameter('num_stacks', 2)
        self.declare_parameter('start_delay', 0.25)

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
        self.min_front_range = 12.0
        self.sensors_logged = False

        self.has_joints = False
        self.actual_lift = 0.0
        self.actual_inner_slide = 0.0
        self.actual_inner_lift = self.INNER_LIFT_STOWED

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
        self.create_subscription(String, '/coordination/transfer_ready', self._transfer_cb, 10)

        self.dt = 0.04  # 25 Hz
        self.timer = self.create_timer(self.dt, self._control_loop)
        self.coord_timer = self.create_timer(0.25, self._publish_coordination)
        self.marker_timer = self.create_timer(2.0, self._publish_arena_markers)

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
        for name, pos in zip(msg.name, msg.position):
            if name == 'fork_lift_joint':
                self.actual_lift = float(pos)
                self.has_joints = True
            elif name == 'inner_slide_joint':
                self.actual_inner_slide = float(pos)
            elif name == 'inner_lift_joint':
                self.actual_inner_lift = float(pos)

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        _, pitch, _ = rpy_from_quaternion(q.x, q.y, q.z, q.w)
        self.imu_pitch = pitch
        self.has_imu = True

    def _scan_cb(self, msg: LaserScan) -> None:
        self.has_scan = True
        # Front +/- 15 deg minimum valid range
        valid = []
        n = len(msg.ranges)
        if n > 0:
            for i, r in enumerate(msg.ranges):
                ang = msg.angle_min + i * msg.angle_increment
                if abs(ang) <= 0.26 and math.isfinite(r) and msg.range_min < r < msg.range_max:
                    valid.append(r)
        self.min_front_range = min(valid) if valid else msg.range_max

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

        self.cmd_lift = slew(self.cmd_lift, self.target_lift, 0.60)
        self.cmd_inner_slide = slew(self.cmd_inner_slide, self.target_inner_slide, 0.50)
        self.cmd_inner_lift = slew(self.cmd_inner_lift, self.target_inner_lift, 0.45)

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

    def _publish_arena_markers(self) -> None:
        """Publish ABU Robocon 2027 arena geometry & green Building Spots for RViz2."""
        arr = MarkerArray()
        stamp = self.get_clock().now().to_msg()
        mid = 0

        def add_box(px, py, pz, sx, sy, sz, rgba, roll=0.0):
            nonlocal mid
            mk = Marker()
            mk.header.frame_id = 'world'
            mk.header.stamp = stamp
            mk.ns = 'robocon_arena'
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
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=self.start_delay,
            ),
            Step(
                kind='drive',
                label='[BR] Drive North along inner corridor lane toward Ramp',
                x=s * 4.35,
                y=3.48,
                speed=1.65,
                tol=0.14,
            ),
            Step(
                kind='drive',
                label='[BR] Align with center of Ramp',
                x=s * 3.50,
                y=3.48,
                speed=1.15,
                tol=0.05,
            ),
            Step(
                kind='turn',
                label='[BR] Face straight up Ramp toward Transfer Area',
                yaw=ramp_yaw,
                tol=0.03,
            ),
            Step(
                kind='line',
                label='[BR] Ride over Ramp onto Transfer Area (z=0.60 m)',
                x=s * 3.50,
                y=-1.35,
                yaw=ramp_yaw,
                speed=1.05,
                tol=0.04,
            ),
            Step(
                kind='turn',
                label='[BR] Turn onto Level 1 platform',
                yaw=face_l1_yaw,
                tol=0.035,
            ),
            Step(
                kind='line',
                label='[BR] Enter Level 1 waiting position beside Transfer Area',
                x=s * 2.26,
                y=-1.38,
                yaw=face_l1_yaw,
                speed=0.80,
                tol=0.05,
            ),
            Step(
                kind='turn',
                label='[BR] Face Transfer Area and wait for Transporter Robot',
                yaw=face_transfer_yaw,
                tol=0.03,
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
        """Build pickup + placement plan for a delivered Transfer Area stack."""
        s = self.team_sign
        sid = int(stack['id'])
        sx = float(stack['x'])
        sy = float(stack['y'])
        face_transfer_yaw = math.pi if s < 0.0 else 0.0
        engage_x = sx - s * self.GRIP_OFFSET
        wait_x = s * 2.26

        # Alternate Building Spots:
        #   1st picked stack -> L1 Building Spot (spot_l1_red_front / blue_front, z=0.60 m)
        #   2nd picked stack -> L2 Building Spot (spot_l2_sw / l2_se, z=0.90 m via 300 mm tri-wheel climb!)
        #   3rd picked stack -> L1 Back Building Spot (spot_l1_red_back / blue_back, z=0.60 m)
        #   4th picked stack -> L2 Back Building Spot (spot_l2_nw / l2_ne, z=0.90 m)
        order = self.stacks_placed
        go_to_l2 = (order % 2 == 1)
        spot_x, spot_y = self._select_building_spot(order, go_to_l2, s)
        self.occupied_spots.add((round(spot_x, 2), round(spot_y, 2)))

        plan: list[Step] = []
        plan.append(Step(kind='set_busy', label=f'[BR Stack {sid}] Reserve Transfer Area', flag_value=True))
        if math.hypot(wait_x - self.x, sy - self.y) > 0.14:
            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Align on L1 with stack y={sy:.2f}',
                x=wait_x,
                y=sy,
                speed=0.80,
                tol=0.10,
            ))
        plan.append(Step(
            kind='turn',
            label=f'[BR Stack {sid}] Face stacked Earth Blocks in Transfer Area',
            yaw=face_transfer_yaw,
            tol=0.025,
        ))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Lower & open dual-tier forks wide (474 mm)',
            lift=self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_OPEN,
            wait_sec=0.25,
        ))
        plan.append(Step(
            kind='line',
            label=f'[BR Stack {sid}] Drive into stacked blocks at ({sx:.2f}, {sy:.2f})',
            x=engage_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=0.34,
            tol=0.018,
        ))
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Clamp both stacked Earth Blocks',
            lift=self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_EARTH,
            wait_sec=0.40,
            carrying=True,
        ))

        # Keep lift_h at 0.38 m for L2 climb (8 cm above 300 mm wall, lower CG & clears mast)
        lift_h = self.LIFT_CLIMB_L2 if go_to_l2 else self.LIFT_CARRY
        plan.append(Step(
            kind='forks',
            label=f'[BR Stack {sid}] Lift stack to {lift_h:.2f} m',
            lift=lift_h,
            clamp_pos=self.CLAMP_EARTH,
            wait_sec=0.65 if go_to_l2 else 0.38,
            carrying=True,
        ))
        plan.append(Step(
            kind='line',
            label=f'[BR Stack {sid}] Back stack out of Transfer Area onto L1',
            x=wait_x,
            y=sy,
            yaw=face_transfer_yaw,
            speed=0.65,
            tol=0.05,
            reverse=True,
            carrying=True,
        ))
        plan.append(Step(kind='set_busy', label=f'[BR Stack {sid}] Release Transfer Area for TR', flag_value=False))

        if not go_to_l2:
            # Place on Level 1 green Building Spot (500 x 500 mm)
            stage_x = s * 2.02
            stage_y = -2.02 if spot_y < 0.0 else 2.02
            diag_yaw = math.atan2(spot_y - stage_y, spot_x - stage_x)
            place_x = spot_x - math.cos(diag_yaw) * self.GRIP_OFFSET
            place_y = spot_y - math.sin(diag_yaw) * self.GRIP_OFFSET

            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Carry stack to L1 Building Spot approach',
                x=stage_x,
                y=stage_y,
                speed=1.00,
                tol=0.09,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Align diagonally with L1 Building Spot ({spot_x:.2f}, {spot_y:.2f})',
                yaw=diag_yaw,
                tol=0.025,
                carrying=True,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Position stack onto L1 Building Spot',
                x=place_x,
                y=place_y,
                yaw=diag_yaw,
                speed=0.40,
                tol=0.020,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Lower stack onto L1 Building Spot (z=0.60 m)',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.38,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Release forks on L1 Building Spot',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.25,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Back clear of placed L1 tower foundation',
                x=stage_x,
                y=stage_y,
                yaw=diag_yaw,
                speed=0.55,
                tol=0.05,
                reverse=True,
            ))
            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Return to L1 waiting spot beside Transfer Area',
                x=wait_x,
                y=-1.38,
                speed=0.95,
                tol=0.08,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Face Transfer Area for next stack',
                yaw=face_transfer_yaw,
                tol=0.03,
            ))
        else:
            # Climb 300 mm step onto Level 2 (z = 0.90 m) using Dual-Chassis (0 deg pitch!)
            climb_y = -0.72 if spot_y < 0.0 else 0.72
            climb_yaw = 0.0 if s < 0.0 else math.pi
            l2_wall_x = s * 1.50
            l2_stage_x = s * 2.22
            l2_approach_x = -s * 0.35   # clean closed-loop drive across L2 before gentle 30 deg turn

            diag_yaw = math.atan2(spot_y - climb_y, spot_x - l2_approach_x)
            place_x = spot_x - math.cos(diag_yaw) * self.GRIP_OFFSET
            place_y = spot_y - math.sin(diag_yaw) * self.GRIP_OFFSET

            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Turn North along L1 corridor toward L2 step',
                yaw=math.pi / 2.0,
                tol=0.035,
                carrying=True,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Drive North to L2 climb lane (y={climb_y:.2f})',
                x=l2_stage_x,
                y=climb_y,
                yaw=math.pi / 2.0,
                speed=0.75,
                tol=0.04,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Square up facing 300 mm L2 vertical wall',
                yaw=climb_yaw,
                tol=0.025,
                carrying=True,
            ))
            plan.append(Step(
                kind='climb_step',
                label=f'[BR Stack {sid}] Dual-chassis climb 300 mm step onto Level 2 (z=0.90 m)',
                x=s * 1.15,
                y=climb_y,
                yaw=climb_yaw,
                wall_x=l2_wall_x,
                target_z=0.90,
                carrying=True,
            ))
            plan.append(Step(
                kind='drive',
                label=f'[BR Stack {sid}] Drive closed-loop across Level 2 to ({l2_approach_x:.2f}, {climb_y:.2f})',
                x=l2_approach_x,
                y=climb_y,
                speed=0.85,
                tol=0.05,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[BR Stack {sid}] Aim at Level 2 Building Spot ({spot_x:.2f}, {spot_y:.2f})',
                yaw=diag_yaw,
                tol=0.025,
                carrying=True,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Position stack onto Level 2 Building Spot',
                x=place_x,
                y=place_y,
                yaw=diag_yaw,
                speed=0.35,
                tol=0.020,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Lower stack onto Level 2 Building Spot (z=0.90 m)',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.50,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[BR Stack {sid}] Release forks on Level 2 Building Spot',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.25,
            ))
            plan.append(Step(
                kind='line',
                label=f'[BR Stack {sid}] Back clear of placed Level 2 stack',
                x=place_x - math.cos(diag_yaw) * 0.36,
                y=place_y - math.sin(diag_yaw) * 0.36,
                yaw=diag_yaw,
                speed=0.45,
                tol=0.04,
                reverse=True,
            ))

        plan.append(Step(kind='mark_placed', label=f'[BR Stack {sid}] Stack {sid} placed on Building Spot!'))

        self.steps = plan
        self.step_idx = 0
        self.waiting_for_stack = False
        self.handled_stack_ids.add(sid)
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
        # Pick the stack closest to L1 (smallest |x|) first so BR never crosses an inner stack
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
                f'Pose=({self.x:.2f}, {self.y:.2f}, {self.z:.2f})'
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

        if step.kind == 'forks':
            self._publish_cmd(0.0, 0.0)
            lift_ok = (not self.has_joints) or (abs(self.actual_lift - step.lift) <= 0.025)
            cmd_ok = abs(self.cmd_lift - step.lift) <= 0.002
            if elapsed >= step.wait_sec and ((lift_ok and cmd_ok) or elapsed >= step.wait_sec + 1.8):
                self._advance()
            return

        if step.kind == 'turn':
            err = wrap_angle(step.yaw - self.yaw)
            max_wz = 1.60 if step.carrying else 2.40
            if abs(err) <= step.tol:
                self._publish_cmd(0.0, 0.0)
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= 0.06:
                    self._advance()
                return

            self.settle_start_time = None
            wz = clamp(3.2 * err, -max_wz, max_wz)
            if abs(wz) < 0.38:
                wz = math.copysign(0.38, err)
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
            max_wz = 1.60 if step.carrying else 2.40

            if abs(yaw_err) > 0.35:
                wz = clamp(3.2 * yaw_err, -max_wz, max_wz)
                if abs(wz) < 0.38:
                    wz = math.copysign(0.38, yaw_err)
                self._publish_cmd(0.0, wz)
                return

            vx = clamp(2.2 * dist, 0.25, step.speed) * max(0.0, math.cos(yaw_err))
            wz = clamp(3.0 * yaw_err, -max_wz, max_wz)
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
            if done:
                self._publish_cmd(0.0, 0.0)
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= 0.06:
                    self._advance()
                return

            self.settle_start_time = None
            lat_angle = clamp(1.4 * left_err, -0.10, 0.10)
            desired_yaw = wrap_angle(step.yaw - lat_angle if step.reverse else step.yaw + lat_angle)
            yaw_err = wrap_angle(desired_yaw - self.yaw)

            max_wz = 1.05 if step.carrying else 1.40
            wz = clamp(3.0 * yaw_err, -max_wz, max_wz)
            min_spd = 0.12 if step.tol <= 0.025 else 0.18
            mag = clamp(2.4 * abs(along_err), min_spd, step.speed)
            vx = -mag if step.reverse else mag
            self._publish_cmd(vx, wz)
            return

        if step.kind == 'climb_step':
            # 6-stage level Dual-Chassis 300 mm step climber onto Level 2 (0 deg pitch!)
            fx = math.cos(step.yaw)
            fy = math.sin(step.yaw)
            lx = -fy
            ly = fx

            past_wall = (self.x - step.wall_x) * fx
            left_err = (step.x - self.x) * lx + (step.y - self.y) * ly
            lat_angle = clamp(1.8 * left_err, -0.15, 0.15)
            yaw_err = wrap_angle(step.yaw + lat_angle - self.yaw)
            wz = clamp(2.8 * yaw_err, -0.60, 0.60)
            phase_elapsed = now - (self.phase_enter_time or now)

            if self.climb_phase == 'approach':
                # Drive until Outer Front Wheels are 3 cm before the 300 mm L2 wall (past_wall = -0.305)
                self._publish_cmd(0.30, wz)
                if past_wall >= -0.305:
                    self._publish_cmd(0.0, 0.0)
                    self.target_inner_lift = self.INNER_LIFT_JACK
                    self.climb_phase = 'jack_up'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] At L2 wall (x={self.x:.3f}) -> jacking Outer Chassis up +33 cm'
                    )
                return

            if self.climb_phase == 'jack_up':
                self._publish_cmd(0.0, 0.0)
                if (
                    abs(self.cmd_inner_lift - self.INNER_LIFT_JACK) <= 0.002
                    and self.z >= 0.912
                    and phase_elapsed >= 0.15
                ):
                    self.target_inner_slide = self.INNER_SLIDE_FRONT
                    self.climb_phase = 'slide_front'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Outer Chassis elevated (z={self.z:.3f}m, pitch={math.degrees(self.pitch):+.1f} deg) '
                        '-> sliding front wheels onto L2'
                    )
                return

            if self.climb_phase == 'slide_front':
                self._publish_cmd(0.0, 0.0)
                if (
                    abs(self.cmd_inner_slide - self.INNER_SLIDE_FRONT) <= 0.002
                    and abs(self.actual_inner_slide - self.INNER_SLIDE_FRONT) <= 0.020
                    and phase_elapsed >= 0.15
                ):
                    self.target_inner_lift = self.INNER_LIFT_BRIDGE
                    self.climb_phase = 'touch_front'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Front wheels over L2 (x={self.x:.3f}) -> touching down front bridge'
                    )
                return

            if self.climb_phase == 'touch_front':
                self._publish_cmd(0.0, 0.0)
                if abs(self.cmd_inner_lift - self.INNER_LIFT_BRIDGE) <= 0.002 and phase_elapsed >= 0.20:
                    self.target_inner_slide = self.INNER_SLIDE_FULL
                    self.climb_phase = 'slide_full'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Bridge seated (z={self.z:.3f}m) -> gliding all 4 wheels onto L2'
                    )
                return

            if self.climb_phase == 'slide_full':
                # Gently roll Outer Wheels forward synced with Inner Slide pushing from L1
                still_sliding = abs(self.cmd_inner_slide - self.INNER_SLIDE_FULL) > 0.002
                self._publish_cmd(0.32 if still_sliding else 0.0, 0.0)
                if (
                    not still_sliding
                    and abs(self.actual_inner_slide - self.INNER_SLIDE_FULL) <= 0.025
                    and phase_elapsed >= 0.20
                ):
                    self._publish_cmd(0.0, 0.0)
                    self.target_inner_lift = self.INNER_LIFT_STOWED
                    self.climb_phase = 'retract_lift'
                    self.phase_enter_time = now
                    self.get_logger().info(
                        f'[BR Dual-Chassis] All 4 Outer Wheels on L2 (x={self.x:.3f}, z={self.z:.3f}m) -> retracting Inner Chassis'
                    )
                return

            if self.climb_phase == 'retract_lift':
                self._publish_cmd(0.0, 0.0)
                if (
                    abs(self.cmd_inner_lift - self.INNER_LIFT_STOWED) <= 0.002
                    and abs(self.actual_inner_lift - self.INNER_LIFT_STOWED) <= 0.020
                    and phase_elapsed >= 0.15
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
                    and phase_elapsed >= 0.12
                ):
                    self.get_logger().info(
                        f'[BR Dual-Chassis] Level 2 climb complete! '
                        f'(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f}m, pitch={math.degrees(self.pitch):+.1f} deg)'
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
        node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
