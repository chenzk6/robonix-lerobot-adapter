# lerobot_plugins — Robonix × LeRobot Adapter Layer

This repository is a **consumer** of Robonix: it discovers and connects to the
capability contracts exposed by robot primitives through Atlas, and adapts any
Robonix embodiment that satisfies those contracts into LeRobot's `Robot` /
`Camera` interfaces. As a result, LeRobot's `record → dataset → train → eval →
rollout` toolchain can be reused without modifying LeRobot core code.

The only artifact connecting the adapter to a specific robot body is one
profile file: `profiles/<embodiment>.yaml`.

## Repository Layout

```text
lerobot_plugins/
├── lerobot_robot_robonix/      # Robot plugin package (lerobot_robot_ prefix -> auto-discovered by LeRobot)
│   └── lerobot_robot_robonix/
│       ├── config_robonix.py   # RobonixRobotConfig (--robot.type=robonix)
│       ├── robot.py            # RobonixRobot(Robot): assembly + lifecycle + forwarding
│       ├── profile.py          # Profile schema/parser: components (chassis/quadruped/arm/gripper/imu) + cameras
│       ├── atlas_client.py     # Atlas discovery/connect + contract validation (ContractMismatch)
│       ├── transport/          # Transport layer
│       │   ├── base.py         # TransportBackend / SubscriptionHandle / PublicationHandle / RPC abstraction
│       │   ├── ros2_docker.py  # ROS 2 bridge backend (docker_exec / local_subprocess)
│       │   ├── grpc_rpc.py     # Direct gRPC caller for `rpc` contracts
│       │   └── mcp_rpc.py      # Streamable-HTTP MCP caller for `rpc` contracts
│       ├── components/         # Generic component layer (one component class per primitive family)
│       │   ├── base.py         # Component ABC, ScalarChannel mapping, unit conversion/limits/rate limiting
│       │   ├── registry.py     # COMPONENT_REGISTRY + build_components()
│       │   ├── velocity.py     # BaseVelocityComponent (shared odom + twist_in implementation)
│       │   ├── chassis.py      # robonix/primitive/chassis   (odom + twist_in + optional move rpc)
│       │   ├── quadruped.py    # robonix/primitive/quadruped (odom + twist_in + move/posture rpc)
│       │   ├── arm.py          # robonix/primitive/arm       (joint_states/joint_command or end_pose/pos_command)
│       │   ├── gripper.py      # robonix/primitive/gripper   (state + move/open/stop/info rpc)
│       │   ├── imu.py          # robonix/primitive/imu       (imu topic_out)
│       │   ├── camera.py       # robonix/primitive/camera    (RGB/depth decoding, intrinsics/extrinsics, snapshot)
│       │   └── execution.py    # Time-based rate limiter, action interpolator, stale-observation error
│       ├── teleoperators/      # Test/fallback teleoperation (ScriptedTeleop, sinusoidal actions, --teleop.type=scripted)
│       ├── ros2_bridge.py      # Parent-side ROS 2 bridge client (docker_exec or local_subprocess + JSON-lines protocol)
│       ├── ros2_bridge_script.py  # rclpy bridge script running in the container / ROS-capable Python
│       └── proto_gen/          # Generated Atlas and Robonix contract stubs (matching this venv's protobuf runtime)
├── profiles/
│   ├── tiago_webots_lite.yaml  # Example profile: Webots Tiago lite (chassis + head camera)
│   └── templates/              # Profile templates for each component kind (arm_joint/arm_end_pose/quadruped/imu/gripper/camera_full)
└── scripts/
    ├── discover_profile.py       # Generate a profile skeleton from the live Atlas catalog (A1 auto-adaptation entry)
    ├── validate_profile.py       # Validate a profile (optionally --live against Atlas contracts)
    ├── smoke_test.py             # Smoke test against a live Robonix stack
    └── test_components_offline.py  # Offline tests for the generic component layer (fake TransportBackend, no Robonix needed)
```

## Why a ROS 2 Bridge Is Needed

LeRobot runs in a Python 3.12 virtual environment (`lerobot_venv`), while ROS 2
Humble (and the `rmw_zenoh` graph inside the Webots simulation container) is
only available to Python 3.10 inside the container. The adapter therefore
injects `ros2_bridge_script.py` into the container via `docker exec -i` (the
`docker_exec` backend), or runs it as a local subprocess with a ROS-capable
Python interpreter (`local_subprocess` backend), and communicates with it over
a JSON-lines protocol on stdin/stdout to subscribe to and publish topics.

If a future environment can `import rclpy` directly from the LeRobot Python
interpreter, an in-process backend can be added without changing any profile or
component code. `rpc` contracts are called directly over gRPC or MCP from the
parent process and do not go through the ROS 2 bridge.

## Installation (Editable, into LeRobot's Virtual Environment)

```bash
V=/path/to/lerobot_venv
UV=uv

# Robonix Python client library
VIRTUAL_ENV=$V $UV pip install --no-deps -e \
  /path/to/robonix/pylib/robonix-api

# This adapter plugin
VIRTUAL_ENV=$V $UV pip install --no-deps -e \
  /path/to/lerobot_plugins/lerobot_robot_robonix
```

## Running Against the Current Tiago Webots Stack

Prerequisite: the `rbnx boot` stack is running (`rbnx caps` shows
`tiago_chassis` and `tiago_camera`).

```bash
$V/bin/python /path/to/lerobot_plugins/scripts/smoke_test.py \
  --profile /path/to/lerobot_plugins/profiles/tiago_webots_lite.yaml --pulse
```

Expected output: the generated features (`x.pos/y.pos/theta.pos/x.vel/y.vel/theta.vel`
plus `head: (480, 640, 3)`), one head camera frame saved to
`/tmp/tiago_lite_head.jpg`, and a successful zero-velocity command. With
`--pulse`, the robot drives forward at about 0.15 m/s for 1 s and `x.pos` in
odometry increases.

## Using the Native LeRobot CLI

```bash
cd /path/to/lerobot
source /path/to/lerobot_venv/bin/activate

lerobot-record --robot.type=robonix \
  --robot.profile=/path/to/lerobot_plugins/profiles/tiago_webots_lite.yaml \
  --robot.id=tiago_lite \
  --dataset.repo_id=<you>/tiago_test --dataset.num_episodes=1 --dataset.fps=10 ...
```

## Adding a New Embodiment (Profile-Only Standard Workflow)

```text
1. Start the robot body in Robonix (rbnx boot; rbnx caps shows its primitives).
2. Generate a profile skeleton from the live Atlas catalog:
   python scripts/discover_profile.py --embodiment <body> \
       --backend docker_exec --container <container_name> --out profiles/<body>.yaml
   # Or --backend local_subprocess (native ROS 2 on a real robot, --python /usr/bin/python3.10)
3. Edit the TODO items in the profile (see profiles/templates/ and the provider's CAPABILITY.md):
   joint names/units/limits, camera names and resolution, velocity limits, pose_limits, etc.
4. Validate (offline schema + features; --live checks contracts against the live Atlas):
   python scripts/validate_profile.py --profile profiles/<body>.yaml --live
5. Run (commands are body-agnostic; only the profile path changes):
   python scripts/smoke_test.py --profile profiles/<body>.yaml
   lerobot-record --robot.type=robonix --robot.profile=profiles/<body>.yaml \
     --teleop.type=scripted ... --dataset.fps=<body control rate>
   lerobot-train --dataset.repo_id=... --policy.type=act --policy.push_to_hub=false ...
```

Key points:

- Dataset metadata automatically records `robot_type = robonix.<embodiment>`;
  `record_sent_action=True` makes the dataset `action` column store the values
  actually dispatched (after clipping/rate limiting).
- `transport.ros2.backend`:
  - `docker_exec` + `container`: ROS 2 inside a simulation/container environment
    (the current Webots setup)
  - `local_subprocess` + `setup` + `python`: native ROS 2 on a real robot (the
    bridge script runs as a local subprocess using a Python interpreter that
    can import `rclpy`; Docker/WSL is not required)
- During `connect()`, `check_profile_contracts()` checks every requirement
  against Atlas: a missing provider, missing contract, or unsupported transport
  raises `ContractMismatch` listing all problems (explicit refusal instead of
  silent adaptation).
- Once the profile passes, `lerobot-record / train / rollout` can be reused with
  zero code changes.
