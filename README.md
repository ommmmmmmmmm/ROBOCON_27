# ROBOCON Bot — Gazebo Simulation & Keyboard Control

Differential-drive robot (`robocon_bot`) built for **ROS 2 Jazzy** and **Gazebo Sim (Harmonic)** with keyboard teleoperation.

## Package Layout

- `src/robocon_bot/urdf/robocon_bot.urdf.xacro` — Differential-drive robot model with `gz-sim-diff-drive-system` and `gz-sim-joint-state-publisher-system` plugins.
- `src/robocon_bot/worlds/robocon_2027.sdf` — 1:1 scale **ABU Robocon 2027 ("The Pursuit of Mustika Nusantara")** arena (11 m × 11 m field, L1/L2 platforms, ramps, stairs, Transfer Areas, Building Spots, Mustika & Central Pillars, 40 Earth Blocks, 12 Sky Blocks, and the Mustika).
- `src/robocon_bot/scripts/generate_robocon_2027_world.py` — Deterministic generator for `worlds/robocon_2027.sdf` using exact dimensions and RGB colors from the V1.1 rulebook.
- `src/robocon_bot/config/bridge.yaml` — `ros_gz_bridge` topic mappings (`/cmd_vel`, `/odom`, `/tf`, `/joint_states`, `/clock`).
- `src/robocon_bot/launch/sim.launch.py` — Starts Gazebo, spawns `robocon_bot`, starts `robot_state_publisher` and `ros_gz_bridge`.
- `src/robocon_bot/scripts/keyboard_teleop.py` — Interactive terminal keyboard controller publishing `geometry_msgs/msg/Twist` to `/cmd_vel`.

## Build

```bash
cd /home/om/Desktop/ROBOCON
source /opt/ros/jazzy/setup.bash
colcon build --symlink-install
```

## Run

**Terminal 1 — Launch Gazebo & spawn the robot:**

```bash
cd /home/om/Desktop/ROBOCON
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch robocon_bot sim.launch.py
```

Optional flags:
- `headless:=true` to run Gazebo without GUI
- `rviz:=true` to also open RViz2
- `spawn_x:=4.35 spawn_y:=-5.15` (defaults to Red Start/Retry Zone `-5.15, -5.15`)

**Terminal 2 — Control the robot with your keyboard:**

```bash
cd /home/om/Desktop/ROBOCON
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 run robocon_bot keyboard_teleop
```

(Standard `ros2 run teleop_twist_keyboard teleop_twist_keyboard` also works out of the box.)

### Keyboard Controls (`keyboard_teleop`)

| Key | Action |
|---|---|
| `W` / `↑` | Forward |
| `S` / `↓` | Backward |
| `A` / `←` | Rotate Left |
| `D` / `→` | Rotate Right |
| `Q` / `E` | Forward + Left / Right |
| `Z` / `C` | Backward + Left / Right |
| `Space` / `X` / `K` | Stop driving |
| `+` (`=`) / `-` | Increase / decrease drive speed |
| `R` / `F` | Raise / lower forklift (`+5 cm` / `-5 cm`, `0.00–0.80 m`) |
| `1` / `2` / `3` | Lift height presets (`0.00 m` / `0.36 m` / `0.62 m`) |
| `G` | Grip Earth Block (`350 mm`) |
| `T` | Grip Sky Block (`200 mm`) |
| `O` | Open / release forks |
| `Esc` / `Ctrl+C` | Stop driving and quit |

Rohan is here, Hello Robocon !
Om is here !
