#!/usr/bin/env python3
"""Autonomous Earth Block stack pickup & Transfer Zone delivery controller for robocon_bot.

Picks up 2-high stacked Earth Blocks from the team's Storage Area using the
dual-tier clamping forks, transports the stacked pair up the ramp, and places
them neatly inside the Transfer Area (1000 x 1000 mm, z = 0.60 m).
"""

from dataclasses import dataclass
import json
import math

from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
import rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from sensor_msgs.msg import JointState
from std_msgs.msg import Bool, Float64, String


def wrap_angle(angle: float) -> float:
    """Wrap angle to [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value to [low, high]."""
    return max(low, min(high, value))


def yaw_from_quaternion(x: float, y: float, z: float, w: float) -> float:
    """Extract yaw (rad) from quaternion."""
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


@dataclass
class Step:
    """Single atomic maneuver in the autonomous mission plan."""

    kind: str
    label: str
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0
    speed: float = 0.5
    tol: float = 0.05
    reverse: bool = False
    lift: float = 0.0
    clamp_pos: float = 0.0
    wait_sec: float = 0.5
    carrying: bool = False


class AutoEarthTransfer(Node):
    """Closed-loop autonomous transporter for stacked Earth Blocks."""

    # Geometry & actuator constants matched to robocon_bot.urdf.xacro and robocon_2027.sdf
    GRIP_OFFSET = 0.380       # base_footprint -> centered 350mm block inside forks
    CLAMP_OPEN = 0.000        # fully open (418 mm inner opening)
    CLAMP_APPROACH = 0.015    # slightly narrowed (388 mm inner opening, clears row 1 by 4 cm)
    CLAMP_EARTH = 0.080       # firm dual-tier grip on 350 mm Earth Block stack
    LIFT_FLOOR = 0.000        # ground / Transfer Area floor contact height
    LIFT_CARRY = 0.180        # raised clear of floor & 9.73 deg ramp bottom transition

    NORTH_LANE_Y = 3.92       # clear corridor north of BR's ramp lane (3.48) and south of Storage (4.50)
    STORAGE_ROW0_Y = 4.78     # front row of Earth Block stacks in Storage Area
    STORAGE_STAGE_X_ABS = 2.75

    def __init__(self) -> None:
        super().__init__('auto_earth_transfer')
        if not self.has_parameter('use_sim_time'):
            self.declare_parameter('use_sim_time', True)
        else:
            self.set_parameters([Parameter('use_sim_time', Parameter.Type.BOOL, True)])

        self.declare_parameter('team', 'auto')
        self.declare_parameter('num_stacks', 2)
        self.declare_parameter('start_delay', 0.4)
        self.declare_parameter('wait_for_builder', True)

        self.team_param = str(self.get_parameter('team').value).lower()
        self.num_stacks = int(clamp(int(self.get_parameter('num_stacks').value), 1, 4))
        self.start_delay = float(self.get_parameter('start_delay').value)
        self.wait_for_builder = bool(self.get_parameter('wait_for_builder').value)

        # Multi-robot handoff coordination state
        self.builder_on_l1 = False
        self.builder_busy_in_transfer = False
        self.delivered_stacks: list[dict] = []
        self.tr_clear_of_transfer = True

        # Robot state from /robot_pose and /joint_states
        self.has_pose = False
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.yaw = 0.0

        self.has_joints = False
        self.actual_lift = 0.0
        self.actual_left_clamp = 0.0
        self.actual_right_clamp = 0.0

        # Smooth fork command state
        self.cmd_lift = 0.0
        self.target_lift = 0.0
        self.target_clamp = 0.0

        # Mission execution state
        self.steps: list[Step] = []
        self.step_idx = 0
        self.step_start_time: float | None = None
        self.settle_start_time: float | None = None
        self.mission_built = False
        self.mission_done = False

        # Publishers & subscribers
        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.lift_pub = self.create_publisher(Float64, '/fork_lift/cmd_pos', 10)
        self.clamp_pub = self.create_publisher(Float64, '/fork_clamp/cmd_pos', 10)
        self.transfer_status_pub = self.create_publisher(String, '/coordination/transfer_ready', 10)

        self.create_subscription(Odometry, '/robot_pose', self._pose_cb, 10)
        self.create_subscription(JointState, '/joint_states', self._joint_cb, 10)
        self.create_subscription(Bool, '/coordination/builder_on_l1', self._builder_on_l1_cb, 10)
        self.create_subscription(Bool, '/coordination/br_busy_in_transfer', self._br_busy_cb, 10)

        self.dt = 0.04  # 25 Hz control loop
        self.timer = self.create_timer(self.dt, self._control_loop)
        self.status_timer = self.create_timer(0.25, self._publish_transfer_status)
        self.get_logger().info(
            f'AutoEarthTransfer initialized (team={self.team_param}, '
            f'num_stacks={self.num_stacks} -> {self.num_stacks * 2} Earth Blocks). '
            'Waiting for /robot_pose...'
        )

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _pose_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.x = float(p.x)
        self.y = float(p.y)
        self.z = float(p.z)
        self.yaw = yaw_from_quaternion(q.x, q.y, q.z, q.w)
        self.has_pose = True

    def _joint_cb(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            if name == 'fork_lift_joint':
                self.actual_lift = float(pos)
                self.has_joints = True
            elif name == 'left_fork_joint':
                self.actual_left_clamp = float(pos)
            elif name == 'right_fork_joint':
                self.actual_right_clamp = float(pos)

    def _builder_on_l1_cb(self, msg: Bool) -> None:
        self.builder_on_l1 = bool(msg.data)

    def _br_busy_cb(self, msg: Bool) -> None:
        self.builder_busy_in_transfer = bool(msg.data)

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
        # Smooth slew rate (~0.60 m/s, matching URDF joint velocity limit) to raise/lower crisply
        max_step = 0.60 * self.dt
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

    def _build_mission(self) -> None:
        if self.team_param == 'red':
            s = -1.0
        elif self.team_param == 'blue':
            s = 1.0
        else:
            s = -1.0 if self.x <= 0.0 else 1.0

        team_name = 'RED' if s < 0.0 else 'BLUE'
        pick_yaw = math.pi if s < 0.0 else 0.0
        ramp_yaw = -math.pi / 2.0
        stage_x = s * self.STORAGE_STAGE_X_ABS

        # Transfer Area drop spots (x in [3.0, 4.0]*s, y in [-1.80, -0.80]).
        # When Builder Robot is active it clears each stack before the next arrives,
        # so TR can deliver dead-center down the ramp (x = s*3.50) with 26 cm margin on both sides.
        if self.wait_for_builder:
            drop_spots = [
                (s * 3.50, -1.38),
                (s * 3.50, -1.38),
                (s * 3.50, -1.38),
                (s * 3.50, -1.38),
            ]
        else:
            drop_spots = [
                (s * 3.73, -1.48),
                (s * 3.31, -1.48),
                (s * 3.73, -1.04),
                (s * 3.31, -1.04),
            ]

        plan: list[Step] = []

        # Initial settle & fork reset (give Builder Robot a short head start in corridor)
        init_wait = max(self.start_delay, 1.4) if self.wait_for_builder else self.start_delay
        plan.append(Step(
            kind='forks',
            label=f'Initialize forks for {team_name} mission',
            lift=self.LIFT_FLOOR,
            clamp_pos=self.CLAMP_OPEN,
            wait_sec=init_wait,
        ))

        # Navigate from Start Zone up the outer corridor (west lane x=s*4.92 so BR has x=s*4.35)
        if self.y < 2.5:
            plan.append(Step(
                kind='drive',
                label='Exit Start Zone to outer corridor',
                x=s * 4.92,
                y=-4.10,
                speed=1.50,
                tol=0.14,
            ))
            plan.append(Step(
                kind='drive',
                label='Drive North along outer corridor',
                x=s * 4.92,
                y=self.NORTH_LANE_Y,
                speed=1.85,
                tol=0.15,
            ))

        for i in range(self.num_stacks):
            block_x = s * (3.72 + i * 0.39)
            block_y = self.STORAGE_ROW0_Y
            engage_x = block_x - s * self.GRIP_OFFSET
            drop_x, drop_y = drop_spots[i]
            place_y = drop_y + self.GRIP_OFFSET
            stack_num = i + 1

            # 1. Move to Storage staging area
            plan.append(Step(
                kind='drive',
                label=f'[Stack {stack_num}] Move to Storage transit point',
                x=stage_x,
                y=self.NORTH_LANE_Y,
                speed=1.65,
                tol=0.10,
            ))
            plan.append(Step(
                kind='drive',
                label=f'[Stack {stack_num}] Align outside Storage Row 0',
                x=stage_x,
                y=block_y,
                speed=1.20,
                tol=0.05,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Pre-set forks for stack approach',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_APPROACH,
                wait_sec=0.18,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[Stack {stack_num}] Face Earth Block stack {stack_num}',
                yaw=pick_yaw,
                tol=0.030,
            ))

            # 2. Engage 2-high Earth Block stack cleanly from the open side
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Drive into 2-block stack at x={block_x:.2f}',
                x=engage_x,
                y=block_y,
                yaw=pick_yaw,
                speed=0.45,
                tol=0.018,
                reverse=False,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Clamp both stacked Earth Blocks',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.35,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Lift 2-block stack to carry height ({self.LIFT_CARRY:.2f} m)',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.35,
                carrying=True,
            ))

            # 3. Extract straight out of Storage Area
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Back stack cleanly out of Storage Area',
                x=stage_x,
                y=block_y,
                yaw=pick_yaw,
                speed=0.75,
                tol=0.05,
                reverse=True,
                carrying=True,
            ))

            # 4. Transit to Ramp entry aligned with exact Transfer Area lane
            plan.append(Step(
                kind='drive',
                label=f'[Stack {stack_num}] Carry stack to North transit lane',
                x=stage_x,
                y=self.NORTH_LANE_Y,
                speed=1.10,
                tol=0.08,
                carrying=True,
            ))
            plan.append(Step(
                kind='drive',
                label=f'[Stack {stack_num}] Align with Ramp lane x={drop_x:.2f}',
                x=drop_x,
                y=self.NORTH_LANE_Y,
                speed=1.05,
                tol=0.04,
                carrying=True,
            ))
            plan.append(Step(
                kind='turn',
                label=f'[Stack {stack_num}] Face straight down Ramp toward Transfer Area',
                yaw=ramp_yaw,
                tol=0.030,
                carrying=True,
            ))

            # Wait until Builder Robot has crossed the ramp onto L1 and is not inside Transfer Area
            if self.wait_for_builder:
                plan.append(Step(
                    kind='wait_ramp_clear',
                    label=f'[Stack {stack_num}] Confirm Ramp & Transfer Area clear of Builder Robot',
                    carrying=True,
                ))

            # 5. Climb straight up Ramp onto Transfer Area and position stack
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Climb Ramp onto Transfer Area ({drop_x:.2f}, {drop_y:.2f})',
                x=drop_x,
                y=place_y,
                yaw=ramp_yaw,
                speed=0.95,
                tol=0.020,
                reverse=False,
                carrying=True,
            ))

            # 6. Lower and release stacked Earth Blocks inside Transfer Area
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Lower 2-block stack onto Transfer Area',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_EARTH,
                wait_sec=0.35,
                carrying=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Release forks from stacked Earth Blocks',
                lift=self.LIFT_FLOOR,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.25,
            ))

            # 7. Back straight off stack, raise forks for ramp clearance, and reverse down Ramp
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Back clear of placed stack',
                x=drop_x,
                y=place_y + 0.45,
                yaw=ramp_yaw,
                speed=0.55,
                tol=0.04,
                reverse=True,
            ))
            plan.append(Step(
                kind='forks',
                label=f'[Stack {stack_num}] Raise forks clear of ramp slope',
                lift=self.LIFT_CARRY,
                clamp_pos=self.CLAMP_OPEN,
                wait_sec=0.32,
            ))
            plan.append(Step(
                kind='line',
                label=f'[Stack {stack_num}] Reverse down Ramp to North lane',
                x=drop_x,
                y=self.NORTH_LANE_Y,
                yaw=ramp_yaw,
                speed=1.35,
                tol=0.08,
                reverse=True,
            ))
            plan.append(Step(
                kind='notify_stack',
                label=f'[Stack {stack_num}] Signal Builder Robot that Stack {stack_num} is ready',
                x=drop_x,
                y=drop_y,
                wait_sec=float(stack_num),
            ))

        self.steps = plan
        self.step_idx = 0
        self.mission_built = True
        self.get_logger().info(
            f'Planned {team_name} mission: {self.num_stacks} stacks '
            f'({self.num_stacks * 2} Earth Blocks), {len(self.steps)} steps.'
        )
        self._start_current_step()

    def _start_current_step(self) -> None:
        if self.step_idx >= len(self.steps):
            self.mission_done = True
            self._publish_cmd(0.0, 0.0)
            self.get_logger().info(
                f'MISSION COMPLETE! Delivered {self.num_stacks} stacked pairs '
                f'({self.num_stacks * 2} Earth Blocks) to the Transfer Area.'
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

        if not self.has_pose:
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

        # Track whether TR is safely off the Transfer Area (y > 0.25)
        self.tr_clear_of_transfer = (self.y > 0.25)

        if step.kind == 'wait_ramp_clear':
            self._publish_cmd(0.0, 0.0)
            if self.builder_on_l1 and not self.builder_busy_in_transfer:
                self._advance()
            return

        if step.kind == 'notify_stack':
            self._publish_cmd(0.0, 0.0)
            self.tr_clear_of_transfer = True
            self.delivered_stacks.append({
                'id': int(round(step.wait_sec)),
                'x': round(step.x, 4),
                'y': round(step.y, 4),
            })
            self._publish_transfer_status()
            self._advance()
            return

        if step.kind == 'forks':
            self._publish_cmd(0.0, 0.0)
            lift_ok = (not self.has_joints) or (abs(self.actual_lift - step.lift) <= 0.022)
            cmd_ok = abs(self.cmd_lift - step.lift) <= 0.002
            if elapsed >= step.wait_sec and ((lift_ok and cmd_ok) or elapsed >= step.wait_sec + 1.5):
                self._advance()
            return

        if step.kind == 'turn':
            err = wrap_angle(step.yaw - self.yaw)
            max_wz = 1.65 if step.carrying else 2.40
            if abs(err) <= step.tol:
                self._publish_cmd(0.0, 0.0)
                if self.settle_start_time is None:
                    self.settle_start_time = now
                elif now - self.settle_start_time >= 0.06:
                    self._advance()
                return

            self.settle_start_time = None
            wz = clamp(3.2 * err, -max_wz, max_wz)
            if abs(wz) < 0.28:
                wz = math.copysign(0.28, err)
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
            max_wz = 1.65 if step.carrying else 2.40

            if abs(yaw_err) > 0.35:
                # Rotate in place before driving to keep path tight and collision-free
                wz = clamp(3.2 * yaw_err, -max_wz, max_wz)
                if abs(wz) < 0.28:
                    wz = math.copysign(0.28, yaw_err)
                self._publish_cmd(0.0, wz)
                return

            vx = clamp(2.2 * dist, 0.24, step.speed) * max(0.0, math.cos(yaw_err))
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
            lat_angle = clamp(2.4 * left_err, -0.22, 0.22)
            desired_yaw = wrap_angle(step.yaw - lat_angle if step.reverse else step.yaw + lat_angle)
            yaw_err = wrap_angle(desired_yaw - self.yaw)

            max_wz = 1.05 if step.carrying else 1.50
            wz = clamp(3.0 * yaw_err, -max_wz, max_wz)

            min_spd = 0.12 if step.tol <= 0.025 else 0.18
            mag = clamp(2.5 * abs(along_err), min_spd, step.speed)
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
        node._publish_cmd(0.0, 0.0)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
