# ROBOCON Bot — Gazebo Simulation & Keyboard Control

Differential-drive robot (`robocon_bot`) built for **ROS 2 Jazzy** and **Gazebo Sim (Harmonic)** with keyboard teleoperation.

## Package Layout

- `src/robocon_bot/urdf/robocon_bot.urdf.xacro` — Transporter Robot (TR): counterbalanced differential-drive chassis with dual-tier clamping forks (handles 2-high stacked Earth Blocks) and world-frame pose feedback (`/robot_pose`).
- `src/robocon_bot/urdf/builder_bot.urdf.xacro` — Builder Robot (BR): **Dual-Chassis** mechanism (Outer 4WD drive chassis + Inner 2-DOF elevating & sliding chassis for 0°-pitch 300 mm Level 2 climbing), wide dual-tier clamping forks (`474 mm` open), 360° 2D LiDAR (`/builder/scan`), 6-axis IMU (`/builder/imu`), Front RGB Camera (`/builder/camera/image_raw`), and 3D world pose (`/builder/robot_pose`).
- `src/robocon_bot/worlds/robocon_2027.sdf` — 1:1 scale **ABU Robocon 2027 ("The Pursuit of Mustika Nusantara")** arena with `gz-sim-sensors-system` and `gz-sim-imu-system` enabled.
- `src/robocon_bot/scripts/generate_robocon_2027_world.py` — Deterministic generator for `worlds/robocon_2027.sdf` using exact dimensions and RGB colors from the V1.1 rulebook.
- `src/robocon_bot/config/bridge.yaml` — `ros_gz_bridge` topic mappings for both TR and BR (drive, dual-chassis lift/slide, forklift, LiDAR, IMU, camera, odometry, TF, clock).
- `src/robocon_bot/config/builder_rviz.rviz` — Pre-configured RViz2 layout showing both robot models in `world` frame, 3D arena & Building Spot markers (`/arena_markers`), Builder 2D LiDAR (`/builder/scan`), Front Camera (`/builder/camera/image_raw`), 3D trajectory (`/builder/path`), and TF frames.
- `src/robocon_bot/launch/sim.launch.py` — Starts Gazebo, spawns both `robocon_bot` (TR) and `builder_bot` (BR), starts both `robot_state_publisher` nodes, `ros_gz_bridge`, RViz2, and coordinated `auto_earth_transfer` + `auto_builder`.
- `src/robocon_bot/scripts/auto_earth_transfer.py` — Autonomous Transporter controller that picks up 2-high stacked Earth Blocks from Storage and delivers them to the Transfer Area with BR handoff coordination.
- `src/robocon_bot/scripts/auto_builder.py` — Autonomous Dual-Chassis Builder controller that rides over the ramp onto Level 1, waits for TR deliveries, picks up stacked Earth Blocks from the Transfer Area, and places them onto Level 1 and Level 2 Building Spots (climbing the 300 mm Level 2 step at 0° pitch).
- `src/robocon_bot/scripts/keyboard_teleop.py` — Interactive terminal keyboard controller publishing `geometry_msgs/msg/Twist` to `/cmd_vel` and fork lift/clamp commands.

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
- `auto:=true` (default) to run the coordinated autonomous Transporter + Builder mission; set `auto:=false` for manual keyboard teleop
- `spawn_builder:=true` (default) to spawn the Dual-Chassis Builder Robot alongside the Transporter Robot
- `num_stacks:=2` (default `2`, range `1`–`4`) to choose how many 2-block stacks (`2`–`8` Earth Blocks) to deliver and place
- `team:=auto` (`auto`, `red`, or `blue`) — automatically detects Red vs. Blue from spawn position
- `rviz:=true` (default when `headless:=false`) to open RViz2 with Builder LiDAR, Camera, Path, and Arena Markers
- `headless:=true` to run Gazebo without GUI
- `spawn_x:=4.35 spawn_y:=-5.15` (Transporter spawn; defaults to Red Start Zone 1 `-5.15, -5.15`)
- `builder_x:=5.15 builder_y:=-5.05` (Builder spawn; defaults to Red Start Zone 2 `-4.35, -5.05`)

You can also run the autonomous node standalone (with `sim.launch.py auto:=false`):

```bash
ros2 run robocon_bot auto_earth_transfer --ros-args -p num_stacks:=2 -p team:=auto
```

**Terminal 2 — Control the robot manually with your keyboard (`auto:=false`):**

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
