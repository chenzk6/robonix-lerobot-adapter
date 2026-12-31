# lerobot_plugins — Robonix × LeRobot 适配层（陈子坤）

本仓库是 Robonix 的**消费者**：通过 Atlas 发现并连接本体 primitive 的能力契约，
把任意满足能力约定的 Robonix 本体适配成 LeRobot 的 `Robot` / `Camera`，使
LeRobot 的 `record → dataset → train → eval → rollout` 工具链无需改核心代码即可复用。
适配层与本体包之间只有一份 `profiles/<embodiment>.yaml`。

## 目录

```text
lerobot_plugins/
├── lerobot_robot_robonix/      # 机器人插件包（lerobot_robot_ 前缀 → LeRobot 自动发现）
│   └── lerobot_robot_robonix/
│       ├── config_robonix.py   # RobonixRobotConfig（--robot.type=robonix）
│       ├── robot.py            # RobonixRobot(Robot)：装配 + 生命周期 + 转发
│       ├── profile.py          # profile schema/解析：components(chassis/quadruped/arm/gripper/imu) + cameras
│       ├── atlas_client.py     # Atlas 发现/连接 + 研A1 契约校验（ContractMismatch）
│       ├── transport/          # 传输层
│       │   ├── base.py         # TransportBackend / SubscriptionHandle / PublicationHandle / RPC 抽象
│       │   └── ros2_docker.py  # ROS2 docker-exec 桥实现（Atlas channel + JSON 行协议）
│       ├── components/         # 通用组件层（每个原语族一个组件类）
│       │   ├── base.py         # Component ABC、ScalarChannel 映射、单位换算/限幅/速率限制
│       │   ├── registry.py     # COMPONENT_REGISTRY + build_components()
│       │   ├── velocity.py     # BaseVelocityComponent（共享 odom + twist_in 实现）
│       │   ├── chassis.py      # robonix/primitive/chassis   (odom + twist_in)
│       │   ├── quadruped.py    # robonix/primitive/quadruped (odom + twist_in)
│       │   ├── arm.py          # robonix/primitive/arm       (joint_states + joint_command)
│       │   ├── gripper.py      # robonix/primitive/gripper   (state + move/open/stop rpc)
│       │   ├── imu.py          # robonix/primitive/imu       (imu topic_out)
│       │   └── camera.py       # robonix/primitive/camera    (CameraComponent: rgb 帧解码 + 时效检查)
│       ├── teleoperators/      # 测试/兜底遥操作（ScriptedTeleop，正弦动作，--teleop.type=scripted）
│       ├── ros2_bridge.py      # 父进程侧 ROS2 bridge 客户端（docker exec 或 local_subprocess + JSON 行协议）
│       ├── ros2_bridge_script.py  # 在容器/本地 ROS-capable Python 中运行的 rclpy 桥接脚本
│       └── proto_gen/          # 由 system/atlas/proto/atlas.proto 生成的 Atlas stub（与本 venv protobuf 匹配）
├── profiles/
│   ├── tiago_webots_lite.yaml  # 示例 profile：Webots Tiago lite（底盘 + 头部相机）
│   └── templates/              # 各类组件 profile 模板（arm_joint/arm_end_pose/quadruped/imu/gripper）
└── scripts/
    ├── discover_profile.py       # 从实时 Atlas 目录生成 profile 骨架（研A1 自动适配入口）
    ├── validate_profile.py       # profile 校验（可 --live 对照 Atlas 契约）
    ├── smoke_test.py             # 对实时 Robonix 栈的冒烟测试
    └── test_components_offline.py  # 通用组件层离线测试（假 TransportBackend，无需 Robonix）
```

## 为什么需要 ROS 2 bridge

LeRobot 跑在 Python 3.12 venv（`~/lerobot_test/.venv`）；ROS 2 Humble 和 Webots
仿真容器里的 `rmw_zenoh` 图只有容器内 Python 3.10 能访问。因此适配层把
`ros2_bridge_script.py` 通过 `docker exec -i` 注入容器运行，父进程通过 stdin/stdout
的 JSON 行协议订阅/发布话题。将来若运行环境本身能在 Python 3.12 里 `import rclpy`，
可替换为进程内实现而不用改 profile 与组件代码。

## 安装（editable，装进 LeRobot 的 venv）

```bash
V=/home/lorry/lerobot_test/.venv
UV=/home/lorry/.local/bin/uv

VIRTUAL_ENV=$V $UV pip install --no-deps -e \
  /home/lorry/.local/share/robonix-console/robonix/pylib/robonix-api
VIRTUAL_ENV=$V $UV pip install --no-deps -e \
  /home/lorry/lerobot_plugins/lerobot_robot_robonix
```

## 对当前 Tiago Webots 栈跑通

前提：`rbnx boot` 栈在运行（`rbnx caps` 能看到 `tiago_chassis`、`tiago_camera`）。

```bash
$V/bin/python /home/lorry/lerobot_plugins/scripts/smoke_test.py \
  --profile /home/lorry/lerobot_plugins/profiles/tiago_webots_lite.yaml --pulse
```

预期输出：features（`x.pos/y.pos/theta.pos/x.vel/y.vel/theta.vel` + `head: (480,640,3)`）、
一帧头部图像存到 `/tmp/tiago_lite_head.jpg`、零速下发成功；
加 `--pulse` 时前进约 0.15 m/s × 1s 后 odom 的 `x.pos` 增大。

## 用 LeRobot 原生 CLI

```bash
cd /home/lorry/lerobot_test/lerobot && source /home/lorry/lerobot_test/.venv/bin/activate
lerobot-record --robot.type=robonix \
  --robot.profile=/home/lorry/lerobot_plugins/profiles/tiago_webots_lite.yaml \
  --robot.id=tiago_lite \
  --dataset.repo_id=<you>/tiago_test --dataset.num_episodes=1 --dataset.fps=10 ...
```

## 新增一个本体（只改 profile 的标准流程）

```text
1. 本体在 Robonix 中启动（rbnx boot；rbnx caps 能看到 primitives）
2. 自动发现骨架：
   python scripts/discover_profile.py --embodiment <body> \
       --backend docker_exec --container <容器名> --out profiles/<body>.yaml
   # 或 --backend local_subprocess（真机本机 ROS2，--python /usr/bin/python3.10）
3. 编辑 profile 的 TODO 项（参考 profiles/templates/ 与提供方 CAPABILITY.md）：
   关节名/单位/限位、相机名与分辨率、速度限幅、pose_limits 等
4. 校验（离线 schema + features，--live 对照实时 Atlas 契约）：
   python scripts/validate_profile.py --profile profiles/<body>.yaml --live
5. 运行（命令与本体无关，只换 profile 路径）：
   python scripts/smoke_test.py --profile profiles/<body>.yaml
   lerobot-record --robot.type=robonix --robot.profile=profiles/<body>.yaml \
     --teleop.type=scripted ... --dataset.fps=<按本体控制频率>
   lerobot-train --dataset.repo_id=... --policy.type=act --policy.push_to_hub=false ...
```

要点：
- 数据集元数据会自动记录 `robot_type = robonix.<embodiment>`；`record_sent_action=True`
  使数据集 action 为实际下发值（限幅/速率限制后）。
- `transport.ros2.backend`：
  - `docker_exec` + `container`：仿真/容器内 ROS2（当前 Webots 环境）
  - `local_subprocess` + `setup` + `python`：真机本机 ROS2（桥脚本用能 import rclpy 的
    解释器本地子进程运行，不需要 Docker/WSL）
- `connect()` 时 `check_profile_contracts()` 逐项对照 Atlas：缺 provider/契约/传输不匹配
  会抛 `ContractMismatch` 并列出所有问题（研 A1：显式拒绝，不静默适配）。
- 通过后 `lerobot-record / train / rollout` 零代码改动复用。
