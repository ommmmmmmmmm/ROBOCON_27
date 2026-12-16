#!/usr/bin/env python3
"""Terminal keyboard teleoperation node for robocon_bot (/cmd_vel + forklift)."""

import select
import sys
import termios
import tty

from geometry_msgs.msg import Twist
import rclpy
from rclpy.node import Node
from std_msgs.msg import Float64


HELP_TEXT = """
============================================================
   ROBOCON Bot Keyboard Teleop (Drive + Forklift)
============================================================
  Drive (/cmd_vel):
    W / Up       : Forward
    S / Down     : Backward
    A / Left     : Rotate Left
    D / Right    : Rotate Right
    Q / E        : Strafe Left / Right (Mecanum)
    Z / C        : Backward + Rotate Left / Right
    Space / X    : Stop driving immediately
    + (=) / -    : Increase / decrease drive speed

  Forklift (/fork_lift/cmd_pos & /fork_clamp/cmd_pos):
    R / F        : Raise / Lower forks (+5 cm / -5 cm)
    1 / 2 / 3    : Height presets (0.00 / 0.36 / 0.62 m)
    G            : Grip Earth Block (350 mm)
    T            : Grip Sky Block (200 mm)
    O            : Open / Release forks

  Esc / Ctrl+C   : Stop driving and quit
============================================================
"""

MOVE_BINDINGS = {
    'w': (1.0, 0.0, 0.0),
    's': (-1.0, 0.0, 0.0),
    'a': (0.0, 0.0, 1.0),
    'd': (0.0, 0.0, -1.0),
    'q': (0.0, 1.0, 0.0),
    'e': (0.0, -1.0, 0.0),
    'z': (-1.0, 0.0, 1.0),
    'c': (-1.0, 0.0, -1.0),
    'i': (1.0, 0.0, 0.0),
    ',': (-1.0, 0.0, 0.0),
    'j': (0.0, 0.0, 1.0),
    'l': (0.0, 0.0, -1.0),
    'u': (1.0, 1.0, 0.0),
    'o': (1.0, -1.0, 0.0),
    'm': (-1.0, 0.0, 1.0),
    '.': (-1.0, 0.0, -1.0),
    'UP': (1.0, 0.0, 0.0),
    'DOWN': (-1.0, 0.0, 0.0),
    'LEFT': (0.0, 0.0, 1.0),
    'RIGHT': (0.0, 0.0, -1.0),
}

# Note: keep 'o' dedicated to Open forks so it never triggers diagonal drive.
MOVE_BINDINGS.pop('o', None)

STOP_KEYS = {' ', 'x', 'k'}

ARROW_MAP = {
    'A': 'UP',
    'B': 'DOWN',
    'C': 'RIGHT',
    'D': 'LEFT',
}

LIFT_PRESETS = {
    '1': 0.00,
    '2': 0.36,
    '3': 0.62,
}


def read_key(timeout: float = 0.05) -> str | None:
    """Read a single key or arrow sequence without blocking indefinitely."""
    ready, _, _ = select.select([sys.stdin], [], [], timeout)
    if not ready:
        return None

    ch = sys.stdin.read(1)
    if ch != '\x1b':
        return ch.lower()

    seq_ready, _, _ = select.select([sys.stdin], [], [], 0.02)
    if not seq_ready:
        return 'ESC'

    ch2 = sys.stdin.read(1)
    if ch2 == '[':
        seq_ready, _, _ = select.select([sys.stdin], [], [], 0.02)
        if seq_ready:
            ch3 = sys.stdin.read(1)
            return ARROW_MAP.get(ch3)
    return None


class KeyboardTeleop(Node):
    """Publishes Twist drive commands and Float64 forklift joint targets."""

    def __init__(self) -> None:
        super().__init__('keyboard_teleop')
        self.declare_parameter('linear_speed', 0.6)
        self.declare_parameter('angular_speed', 1.5)

        self.linear_speed = float(self.get_parameter('linear_speed').value)
        self.angular_speed = float(self.get_parameter('angular_speed').value)
        self.linear_dir = 0.0
        self.strafe_dir = 0.0
        self.angular_dir = 0.0

        self.lift_pos = 0.0
        self.lift_target = 0.0
        self.clamp_pos = 0.0
        self.clamp_label = 'OPEN'

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.lift_pub = self.create_publisher(Float64, '/fork_lift/cmd_pos', 10)
        self.clamp_pub = self.create_publisher(Float64, '/fork_clamp/cmd_pos', 10)
        self.timer = self.create_timer(0.1, self.publish_all)

    def publish_drive(self) -> None:
        msg = Twist()
        msg.linear.x = self.linear_dir * self.linear_speed
        msg.linear.y = self.strafe_dir * self.linear_speed
        msg.angular.z = self.angular_dir * self.angular_speed
        self.cmd_pub.publish(msg)

    def publish_forklift(self) -> None:
        max_step = 0.035  # 0.35 m/s smooth mast slew at 10 Hz
        diff = self.lift_target - self.lift_pos
        if abs(diff) <= max_step:
            self.lift_pos = self.lift_target
        else:
            self.lift_pos += max_step if diff > 0.0 else -max_step

        lift_msg = Float64()
        lift_msg.data = self.lift_pos
        self.lift_pub.publish(lift_msg)

        clamp_msg = Float64()
        clamp_msg.data = self.clamp_pos
        self.clamp_pub.publish(clamp_msg)

    def publish_all(self) -> None:
        self.publish_drive()
        self.publish_forklift()

    def stop_drive(self) -> None:
        self.linear_dir = 0.0
        self.strafe_dir = 0.0
        self.angular_dir = 0.0
        self.publish_drive()

    def status_line(self) -> str:
        vx = self.linear_dir * self.linear_speed
        vy = self.strafe_dir * self.linear_speed
        wz = self.angular_dir * self.angular_speed
        return (
            f'\rDrive: vx={vx:+.2f} vy={vy:+.2f} wz={wz:+.2f} | '
            f'Forks: lift={self.lift_target:.2f}m [{self.clamp_label}]   '
        )


def main() -> None:
    if not sys.stdin.isatty():
        print('keyboard_teleop requires an interactive terminal (TTY).', file=sys.stderr)
        sys.exit(1)

    settings = termios.tcgetattr(sys.stdin)
    rclpy.init()
    node = KeyboardTeleop()

    try:
        tty.setraw(sys.stdin.fileno())
        sys.stdout.write(HELP_TEXT.replace('\n', '\r\n'))
        sys.stdout.write(node.status_line())
        sys.stdout.flush()

        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            key = read_key(timeout=0.05)
            if key is None:
                continue

            if key in ('\x03', 'ESC'):
                break
            if key in STOP_KEYS:
                node.linear_dir = 0.0
                node.strafe_dir = 0.0
                node.angular_dir = 0.0
            elif key in MOVE_BINDINGS:
                node.linear_dir, node.strafe_dir, node.angular_dir = MOVE_BINDINGS[key]
            elif key in ('+', '='):
                node.linear_speed = min(node.linear_speed * 1.1, 2.0)
                node.angular_speed = min(node.angular_speed * 1.1, 3.0)
            elif key in ('-', '_'):
                node.linear_speed = max(node.linear_speed * 0.9, 0.1)
                node.angular_speed = max(node.angular_speed * 0.9, 0.2)
            elif key == 'r':
                node.lift_target = min(round(node.lift_target + 0.05, 2), 0.80)
            elif key == 'f':
                node.lift_target = max(round(node.lift_target - 0.05, 2), 0.00)
            elif key in LIFT_PRESETS:
                node.lift_target = LIFT_PRESETS[key]
            elif key == 'g':
                node.clamp_pos = 0.115
                node.clamp_label = 'EARTH GRIP'
            elif key == 't':
                node.clamp_pos = 0.135
                node.clamp_label = 'SKY GRIP'
            elif key == 'o':
                node.clamp_pos = 0.000
                node.clamp_label = 'OPEN'
            else:
                continue

            node.publish_all()
            sys.stdout.write(node.status_line())
            sys.stdout.flush()
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        node.stop_drive()
        print('\nStopping robot and exiting.')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
