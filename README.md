# `hrl_bot` — Autonomous Floor-Cleaning & Corridor Navigation Robot (ROS 2 Humble)

ROS 2 Humble differential-drive robot simulation in Ignition Gazebo (`ros_gz_sim`). Implements multi-waypoint navigation (**Task A**), behavior-tree branching corridor exploration (**Task B**), custom boustrophedon corridor coverage with return-to-home (**Task C**), and an independent `twist_mux` safety watchdog.

See [src/hrl_bot/REPORT.md](src/hrl_bot/REPORT.md) for quantitative results, EKF/odometry notes, coverage metrics, and failure analysis.

---

## System Architecture

![System Architecture](src/hrl_bot/docs/architecture.png)

## Package Layout

```text
HRL_Assignment-1/
├── README.md                           # Main project overview, diagrams & run guide
└── src/hrl_bot/
    ├── config/                         # YAML parameters
    │   ├── amcl_localization.yaml      # AMCL + map_server params (initial_pose 0,0,0)
    │   ├── branches.yaml               # Task B branches, dead-end & blocked detection
    │   ├── coverage.yaml               # Task C coverage, Hybrid Nav2 toggle & return-home
    │   ├── ekf.yaml                    # robot_localization 2D EKF (/odom + /imu)
    │   ├── navigation.yaml             # Nav2 MPPI, local/global costmaps, Navfn
    │   ├── safety_watchdog.yaml        # Sensor timeouts & 0.10m/0.13m US E-stop hysteresis
    │   ├── slam_toolbox_mapping.yaml   # slam_toolbox async mapping params
    │   ├── twist_mux_locks.yaml        # twist_mux dead-man lock (/safety/e_stop_lock)
    │   ├── twist_mux_topics.yaml       # twist_mux channels (/cmd_vel_safety, _cov, /cmd_vel)
    │   └── waypoints.yaml              # Task A waypoints & blocked-waypoint policy
    ├── description/                    # URDF/Xacro geometry, DiffDrive & noisy sensors
    ├── docs/                           # Architecture, TF tree & Task/Safety diagrams
    ├── launch/                         # launch_sim, navigation, localization, mapping, rsp
    ├── maps/                           # Pre-built PGM/YAML maps: map_a, map_b, map_c
    ├── rviz/                           # RViz configs (navigation, localization, mapping)
    ├── scripts/
    │   ├── waypoint_manager_node.py    # Task A waypoint mission manager
    │   ├── branch_explorer_bt.py       # Task B py_trees branch explorer
    │   ├── coverage_planner_node.py    # Task C thin coverage orchestrator
    │   ├── coverage/                   # grid_planner, obstacle_avoidance, follower, metrics, nav2_bridge
    │   ├── safety_watchdog_node.py     # Sensor timeout lock & <0.10m directional US E-stop
    │   ├── depth_points_node.py        # Ground-filtered RGBD cloud + 3.4m clearing ring
    │   ├── ultrasonic_range_node.py    # LaserScan-to-Range converter (4x US sensors)
    │   └── crossing_obstacle_node.py   # Dynamic crossing box driver in hrl_world.sdf
    ├── srv/                            # AddWaypoint.srv, CancelWaypoint.srv, ReorderWaypoints.srv
    ├── worlds/                         # hrl_world.sdf (Tasks A/B/C) & test_warehouse.sdf
    ├── CMakeLists.txt
    ├── package.xml
    └── REPORT.md                       # Quantitative metrics & honest failure analysis
```

---

## Robot Design & Sensors

### Chassis Sizing & Cleaning Dynamics

The robot dimensions and mass are tuned in [robot_core.xacro](src/hrl_bot/description/robot_core.xacro), [inertial_macros.xacro](src/hrl_bot/description/inertial_macros.xacro), and [gazebo_control.xacro](src/hrl_bot/description/gazebo_control.xacro) to represent a compact indoor floor-cleaning robot:

- **Dimensions (`0.60 m × 0.50 m × 0.20 m`, `0.62 m` wheel-to-wheel width):** Rear drive wheels (`0.10 m` radius, `0.05 m` wide, `wheel_separation = 0.57 m`) sit `0.15 m` ahead of the rear edge with a front caster (`0.06 m` radius at `caster_x = 0.49 m`). The `0.62 m` total sweep width covers a `~1.9 m` corridor cleanly in **3 lanes** (`~0.558 m` spacing at `10%` overlap).
- **Mass & Contact Physics (`8.0 kg` chassis, `~10.57 kg` total):** Analytical solid-body inertias combine with high wheel traction (`mu1 = mu2 = 0.8`, `kp = 1e6`, `kd = 100`) and a near-frictionless caster (`mu = 0.001`) for predictable turning without caster scrub.
- **Speed Limits:** Gazebo `DiffDrive` and Nav2 `velocity_smoother` allow up to `±0.50 m/s` linear and `±1.0 rad/s` angular velocity. Floor coverage intentionally cruises slower at **`0.35 m/s`** and **`0.65 rad/s`** ([coverage.yaml](src/hrl_bot/config/coverage.yaml)) to reduce wheel slip and improve obstacle scan density near walls.

### Realistic Sensor Suite (All with Gaussian Noise)

| Sensor | Link / Rate | Range & FOV | Gaussian Noise | Navigation Role |
|---|---|---|---|---|
| **2D LiDAR** ([lidar.xacro](src/hrl_bot/description/lidar.xacro)) | `lidar_link` @ `12 Hz` | `0.05–12.0 m`, `360°` (`360` rays) | `σ = 0.01 m` | SLAM, AMCL, costmap (`z = 0.25 m`, intentionally above floor boxes) |
| **4× Ultrasonic** ([ultrasonic.xacro](src/hrl_bot/description/ultrasonic.xacro)) | `us_{front,rear}_{left,right}_link` @ `10 Hz` | `0.02–4.0 m`, `±0.15 rad` (`7×5` cone) | `σ = 0.01 m` | Low/glass floor obstacles (`z = 0.09 m`), costmap `RangeSensorLayer`, E-stop |
| **RGB-D Camera** ([depth_camera.xacro](src/hrl_bot/description/depth_camera.xacro)) | `camera_link` @ `30 Hz` (`8 Hz` cloud) | `0.3–15.0 m`, `1.25 rad` (`320×240`) | `σ = 0.007 m` | Ground-filtered `0.06–0.75 m` low obstacle point cloud + `3.4 m` clearing ring |
| **IMU (9-axis)** ([imu.xacro](src/hrl_bot/description/imu.xacro)) | `imu_link` @ `50 Hz` | Gyro + Accel | `0.002 rad/s`, `0.02 m/s²` | Fused with wheel `/odom` in `ekf_filter_node` (`30 Hz` 2D EKF) |

### TF Tree

`ekf_filter_node` fuses `/odom` (`vx, vyaw`) and `/imu` (`vyaw`) and is the sole publisher of `odom -> base_footprint` (`~31 Hz`), while `robot_state_publisher` publishes robot links and sensors:

![TF Tree](src/hrl_bot/docs/frames.png)

---

## Mission Capabilities & Safety Flows

### Task A — Dynamic Waypoint Navigation (`waypoint_manager_node.py`)

Sequential `NavigateToPose` mission (`Home -> A -> B -> C -> Home`) configured in [waypoints.yaml](src/hrl_bot/config/waypoints.yaml). Supports live runtime queue changes via `/waypoints/add`, `/waypoints/cancel`, `/waypoints/reorder`, `/waypoints/start`, and `/waypoints/abort`, plus a configurable **`retry` → `skip` / `abort`** policy on blocked or stalled goals (`35 s` stall / `120 s` goal timeout).

![Task A Waypoint State Machine](src/hrl_bot/docs/task_a_waypoint.png)

### Task B — Branching Corridor Exploration (`branch_explorer_bt.py`)

Orchestrated with **`py_trees`** (`5 Hz` tick) across four branches in [branches.yaml](src/hrl_bot/config/branches.yaml) (`Branch_1`, `Branch_2_DeadEnd`, `Branch_3_Blocked`, `Branch_4`). If `Enter_{branch}` detects a full-width blockage (`< 1.05 m` across `±0.30 rad` for `3` scans when `dist > 1.2 m`) or stalls (`> 20 s`), the selector falls back cleanly to `Recover_{branch}` (`SafeBackoutBehaviour` + exit pose) and finishes back at `b_home`.

![Task B Behavior Tree](src/hrl_bot/docs/task_b_behavior_tree.png)

### Task C — Dynamic Corridor Coverage (`coverage_planner_node.py`)

Custom coverage pipeline under [scripts/coverage/](src/hrl_bot/scripts/coverage/): extracts reachable floor via BFS, computes Chamfer wall distance, splits arbitrary room/corridor topologies via Boustrophedon Cellular Decomposition (BCD), links cells using weighted Dijkstra, tracks footprint coverage/overlap %, and returns to the initial start pose. Supports an optional hybrid toggle (`use_nav2_transit_return`) to hand `TRANSIT` and `RETURN` legs to Nav2 while keeping the custom `VelocityController` on `LANE` and `SHIFT` passes.

![Task C Coverage State Machine](src/hrl_bot/docs/task_c_coverage.png)

### Independent Safety Watchdog & `twist_mux` Gate (`safety_watchdog_node.py`)

Every velocity source (`/cmd_vel_safety`, `/cmd_vel_cov`, `/cmd_vel`) routes through `twist_mux` to `/cmd_vel_out` (Gazebo `DiffDrive`):

- **Sensor Timeout Lock (`/safety/e_stop_lock`, `priority 255`):** Engages if `/scan`, `/odometry/filtered`, `/camera/points_filtered`, or any `/us/*/range` stops updating (after `8.0 s` startup grace), or if `safety_watchdog_node` itself crashes (`1.0 s` dead-man lock).
- **Close-Range Directional Ultrasonic E-Stop (`/cmd_vel_safety`, `priority 100`):** Triggers below `0.10 m` (releases above `0.13 m`) and clamps only linear velocity *toward* the hazard while leaving turns (`wz`) and backing out unblocked.

![Safety Watchdog and twist_mux Gate](src/hrl_bot/docs/safety_watchdog.png)

---

## Key Design Decisions

1. **Single EKF TF Source:** `gazebo_control.xacro` keeps Ignition's `odom -> base_footprint` `/tf` unbridged in [launch_sim.launch.py](src/hrl_bot/launch/launch_sim.launch.py) so `ekf_filter_node` ([ekf.yaml](src/hrl_bot/config/ekf.yaml)) is the single authority, avoiding TF conflicts.
2. **Custom Coverage Controller + Optional Hybrid Nav2:** Standard Nav2 `local_costmap` inflation (`0.55 m`) repels too far from outer lanes inside a `1.91 m` corridor. Keeping custom lookahead + wall-repulsion control on `LANE`/`SHIFT` segments maximizes swept corridor width while allowing Nav2 on `TRANSIT`/`RETURN` when enabled.
3. **Shadow Extrusion + Depth Clearing Ring:** [depth_points_node.py](src/hrl_bot/scripts/depth_points_node.py) injects a `3.4 m` clearing ring so Nav2 `voxel_layer` clears moving obstacles, while `coverage_planner_node.py` filters points past `obs_detect_dist + 0.90 m` so the clearing ring never causes false detours. Sensed blocking boxes get `0.65 m` backward shadow extrusion before `22.0 s` detour planning.
4. **Layered Collision Avoidance:** Coverage slows below `0.29 m` and stops at `0.14 m`, Nav2 inflates by `0.55 m`, and the independent watchdog only fires below `0.10 m`, keeping normal navigation smooth without planner disruption.

---

## Tuning Notes

| Component | File | Key Tuned Parameters |
|---|---|---|
| **Footprint & Diff-Drive** | [navigation.yaml](src/hrl_bot/config/navigation.yaml) | Footprint `[[0.45, 0.31], [0.45, -0.31], [-0.15, -0.31], [-0.15, 0.31]]`, `min_y_velocity_threshold: 0.001`, `xy/yaw_goal_tolerance: 0.25`. |
| **Costmaps & Sensors** | [navigation.yaml](src/hrl_bot/config/navigation.yaml) | `inflation_radius: 0.55`, `/scan` (`0–2.5 m`), `/camera/points_filtered` (`0.06–0.75 m` Z, `0.30–3.0 m`), `/us/*/range` (`RangeSensorLayer`). |
| **Coverage Geometry** | [coverage.yaml](src/hrl_bot/config/coverage.yaml) | `robot_width: 0.62`, `overlap: 0.10` (`0.558 m` lane pitch), `wall_clearance: 0.10`, `end_turn_margin: 0.66`, `revisit_travel_m: 0.75`. |
| **Reactive Detours** | [coverage.yaml](src/hrl_bot/config/coverage.yaml) | `obs_detect_dist: 0.85`, `obs_wait_sec: 1.2`, `bypass_margin: 0.28`, `wall_repel_gain: 3.0`, `us_stop_dist: 0.14`. |
| **Safety Watchdog** | [safety_watchdog.yaml](src/hrl_bot/config/safety_watchdog.yaml) | `us_estop_dist: 0.10`, `us_release_dist: 0.13`, `startup_grace_sec: 8.0`, timeouts: `odom=1.0 s`, `scan=1.5 s`, `us=1.5 s`, `depth=2.0 s`. |
| **Task B Branch Block** | [branches.yaml](src/hrl_bot/config/branches.yaml) | `blocked_scan_dist_m: 1.05`, `blocked_cone_half_rad: 0.30`, `blocked_confirm_scans: 3`, `recovery_backup_sec: 2.0`. |

---

## Known Limitations

- **Default `(0, 0, 0)` AMCL Initial Pose:** [amcl_localization.yaml](src/hrl_bot/config/amcl_localization.yaml) sets `set_initial_pose: true` at `(0, 0, 0)` to match the `task:=a|b|c` spawn presets. If you override `spawn_x/y/yaw`, set **2D Pose Estimate** in RViz before launching a mission node.
- **Extended Sensor Lock (`> 10 s`) vs. Nav2:** Nav2's `SimpleProgressChecker` times out after `10 s` if the watchdog holds the robot stopped. **Task A** retries after recovery (`max_retries: 2`) and **Hybrid Task C** falls back to custom Dijkstra, whereas **Task B** marks an aborted branch skipped without retrying.
- **Non-Periodic `/amcl_pose`:** AMCL only publishes on motion (`>= 0.25 m` or `>= 0.20 rad`), so timeout monitoring covers continuous streams (`/scan`, `/odometry/filtered`, `/camera/points_filtered`, `/us/*/range`) rather than `/amcl_pose`.
- **2D Obstacle Memory (`22 s`) & Vertical Blind Spots:** Coverage detour masks expire after `22 s`. Overhanging obstacles completely outside both the 2D LiDAR plane and the `0.06–0.75 m` depth camera band rely on the `< 0.10 m` ultrasonic E-stop gate.
- **ROS 2 Humble Parameter Compatibility:** Do not add `costmap_update_timeout` to `planner_server` in [navigation.yaml](src/hrl_bot/config/navigation.yaml) on ROS 2 Humble.

---

## Setup & How to Run

### 1. Install Dependency & Build (One-Time)

```bash
sudo apt update && sudo apt install -y ros-humble-twist-mux
cd ~/HRL_Assignment-1
colcon build --packages-select hrl_bot --symlink-install
source install/setup.bash
```

> Source `~/HRL_Assignment-1/install/setup.bash` in each new terminal.

### Task A — Dynamic Waypoint Navigation (`map_a`)

```bash
# Terminal 1: Sim + EKF + twist_mux + safety watchdog
ros2 launch hrl_bot launch_sim.launch.py task:=a

# Terminal 2: Localization + Nav2
ros2 launch hrl_bot navigation.launch.py task:=a

# Terminal 3 (optional): Crossing obstacle in Gazebo
ros2 run hrl_bot crossing_obstacle_node.py --ros-args -p use_sim_time:=true

# Terminal 4: Waypoint manager
ros2 run hrl_bot waypoint_manager_node.py --ros-args -p use_sim_time:=true
```

Runtime services:
```bash
ros2 service call /waypoints/add hrl_bot/srv/AddWaypoint "{name: 'Urgent', x: 2.0, y: 1.0, yaw: 0.0, index: 0}"
ros2 service call /waypoints/cancel hrl_bot/srv/CancelWaypoint "{name: 'Urgent'}"
ros2 service call /waypoints/reorder hrl_bot/srv/ReorderWaypoints "{ordered_names: ['A', 'C', 'B', 'Home']}"
ros2 topic echo /waypoints/status
```

### Task B — Branching Corridor Exploration (`map_b`)

```bash
# Terminal 1
ros2 launch hrl_bot launch_sim.launch.py task:=b

# Terminal 2
ros2 launch hrl_bot navigation.launch.py task:=b

# Terminal 3
ros2 run hrl_bot branch_explorer_bt.py --ros-args -p use_sim_time:=true
```
Check outcomes: `ros2 topic echo /branch_mission/status`.

### Task C — Autonomous Corridor Coverage (`map_c` or any `/map`)

```bash
# Terminal 1
ros2 launch hrl_bot launch_sim.launch.py task:=c

# Terminal 2
ros2 launch hrl_bot navigation.launch.py task:=c

# Terminal 3 (custom controller default)
ros2 run hrl_bot coverage_planner_node.py --ros-args -p use_sim_time:=true

# Optional Hybrid mode (Nav2 for TRANSIT/RETURN, custom controller for LANE/SHIFT)
ros2 run hrl_bot coverage_planner_node.py --ros-args -p use_sim_time:=true -p use_nav2_transit_return:=true
```
Check coverage/overlap metrics: `ros2 topic echo /coverage/metrics`.

### Fault Injection & Watchdog Checks

```bash
ros2 topic echo /safety/status
ros2 topic echo /safety/e_stop_lock
ros2 topic echo /cmd_vel_out
```
- **Dead-man lock:** Stop `safety_watchdog_node` → `twist_mux` locks `/cmd_vel_out` after `1.0 s`.
- **Sensor timeout & recovery:** Kill `ultrasonic_range_node` → `/safety/e_stop_lock` becomes `true` within `1.5 s`; restart `ros2 run hrl_bot ultrasonic_range_node.py --ros-args -p use_sim_time:=true` to auto-recover.
- **Close-range E-stop:** Placing an obstacle `< 0.10 m` ahead clamps `linear.x` forward commands to `0.0` while turns and backing out stay unblocked.

### Optional — Standalone SLAM Mapping

```bash
ros2 launch hrl_bot launch_sim.launch.py task:=c
ros2 launch hrl_bot mapping.launch.py
ros2 run nav2_map_server map_saver_cli -f ~/HRL_Assignment-1/src/hrl_bot/maps/my_map
```
