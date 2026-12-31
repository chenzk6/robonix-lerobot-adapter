"""Embodiment profile: the per-body contract between Robonix primitives and LeRobot.

A profile declares which capability components a body exposes (chassis,
quadruped, arm, gripper, imu), which Robonix contracts back them and the
mapping details (joint names/order, units, limits, camera specs). Component
classes are generic; only profiles differ between bodies.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .components.base import normalize_unit, unit_factor
from .transport.base import CapabilityRequirement

KNOWN_COMPONENTS = ("chassis", "quadruped", "arm", "gripper", "imu")


class ProfileError(ValueError):
    """Raised when a profile is malformed or asks for unsupported features."""


@dataclass
class Ros2Transport:
    container: str = ""
    setup: str = "/opt/ros/humble/setup.bash"
    backend: str = "docker_exec"
    python: str = "python3"  # interpreter to run the bridge with (local_subprocess)
    # extra environment variables injected into the bridge process
    # (e.g. RMW_IMPLEMENTATION=rmw_zenoh_cpp, ROS_DOMAIN_ID=0 on native robots)
    env: dict[str, str] = field(default_factory=dict)
    grpc_timeout_s: float = 5.0
    mcp_timeout_s: float = 5.0
    mcp_enabled: bool = True
    # backend == "ssh" settings: run the ROS2 bridge on a remote robot host
    host: str = ""
    user: str = ""
    port: int = 22
    identity_file: str = ""
    control_path: str = ""  # existing SSH ControlMaster socket (optional)


@dataclass
class CameraSpec:
    name: str
    provider: str
    contract: str
    msg_type: str = "sensor_msgs/Image"
    qos: str = "best_effort"
    fps: int = 15
    width: int = 640
    height: int = 480
    max_frame_age_ms: int = 1500
    # Optional capabilities (interface catalog primitive/camera.md)
    depth_contract: str | None = None
    depth_qos: str = "best_effort"
    intrinsics_contract: str | None = None
    intrinsics_qos: str = "latched"
    extrinsics_contract: str | None = None
    extrinsics_qos: str = "latched"
    snapshot_contract: str | None = None  # rpc (grpc or mcp); not required unless used
    depth_snapshot_contract: str | None = None  # rpc (grpc or mcp); not required unless used

    def requirements(self) -> list[CapabilityRequirement]:
        comp = f"camera:{self.name}"
        out = [CapabilityRequirement(comp, self.provider, self.contract, ("ros2",))]
        if self.depth_contract:
            out.append(CapabilityRequirement(comp, self.provider, self.depth_contract, ("ros2",)))
        if self.intrinsics_contract:
            out.append(CapabilityRequirement(comp, self.provider, self.intrinsics_contract, ("ros2",)))
        if self.extrinsics_contract:
            out.append(CapabilityRequirement(comp, self.provider, self.extrinsics_contract, ("ros2",)))
        return out

    def requirement(self) -> CapabilityRequirement:
        return self.requirements()[0]


# ---------------------------------------------------------------------------
# Component specs (mirror the Robonix primitive interface catalog)
# ---------------------------------------------------------------------------


@dataclass
class BaseVelocitySpec:
    """Shared by `robonix/primitive/chassis` and `robonix/primitive/quadruped`:
    `odom` (topic_out, nav_msgs/Odometry) + `twist_in` (topic_in, geometry_msgs/Twist)."""

    provider: str
    odom_contract: str = ""
    twist_in_contract: str = ""
    odom_msg_type: str = "nav_msgs/Odometry"
    twist_msg_type: str = "geometry_msgs/Twist"
    odom_qos: str = "reliable"
    twist_qos: str = "reliable"
    max_linear_vel: float = 0.4
    max_linear_y_vel: float = 0.0
    max_angular_vel: float = 0.8
    state_stale_s: float = 2.0
    move_contract: str = ""  # optional rpc one-shot move contract
    posture_contract: str | None = None  # optional rpc posture set (e.g. chassis/posture)
    get_posture_contract: str | None = None  # optional rpc posture read

    def requirements(self, component: str) -> list[CapabilityRequirement]:
        return [
            CapabilityRequirement(component, self.provider, self.odom_contract, ("ros2",)),
            CapabilityRequirement(component, self.provider, self.twist_in_contract, ("ros2",)),
        ]


@dataclass
class ChassisSpec(BaseVelocitySpec):
    odom_contract: str = "robonix/primitive/chassis/odom"
    twist_in_contract: str = "robonix/primitive/chassis/twist_in"
    move_contract: str = "robonix/primitive/chassis/move"


@dataclass
class QuadrupedSpec(BaseVelocitySpec):
    odom_contract: str = "robonix/primitive/quadruped/odom"
    twist_in_contract: str = "robonix/primitive/quadruped/twist_in"
    move_contract: str = "robonix/primitive/quadruped/move"
    posture_contract: str | None = "robonix/primitive/quadruped/posture"


@dataclass
class JointSpec:
    """One arm joint mapped by NAME (never positional assumptions when the
    provider's JointState carries names)."""

    lerobot_key: str
    provider_name: str
    unit: str = "rad"
    scale: float = 1.0
    offset: float = 0.0
    limits: tuple[float, float] | None = None
    max_relative: float | None = None
    provider_index: int | None = None  # fallback when JointState.name is empty


@dataclass
class ArmSpec:
    provider: str
    state_contract: str = "robonix/primitive/arm/joint_states"
    command_contract: str = "robonix/primitive/arm/joint_command"
    state_msg_type: str = "sensor_msgs/JointState"
    command_msg_type: str = "sensor_msgs/JointState"
    state_qos: str = "reliable"
    command_qos: str = "reliable"
    joints: list[JointSpec] = field(default_factory=list)
    action_mode: str = "joint_position"  # "joint_position" | "end_pose"
    max_relative_target: float | None = None
    control_freq: float | None = None
    state_stale_s: float = 2.0
    # end_pose mode contracts (interface catalog primitive/arm.md):
    end_pose_contract: str = "robonix/primitive/arm/end_pose"
    pos_command_contract: str = "robonix/primitive/arm/pos_command"
    pose_msg_type: str = "geometry_msgs/Pose"
    end_pose_qos: str = "reliable"
    pos_command_qos: str = "reliable"
    pose_prefix: str = "ee"
    # optional per-axis workspace limits for end_pose commands: {"x": [lo,hi], ...}
    pose_limits: dict[str, tuple[float, float]] | None = None

    def requirements(self, component: str) -> list[CapabilityRequirement]:
        if self.action_mode == "end_pose":
            return [
                CapabilityRequirement(component, self.provider, self.end_pose_contract, ("ros2",)),
                CapabilityRequirement(component, self.provider, self.pos_command_contract, ("ros2",)),
            ]
        return [
            CapabilityRequirement(component, self.provider, self.state_contract, ("ros2",)),
            CapabilityRequirement(component, self.provider, self.command_contract, ("ros2",)),
        ]


@dataclass
class GripperSpec:
    """`gripper/state` (topic_out) for observation; `gripper/move` (rpc) for
    commands. `open`/`stop`/`info` are optional RPCs per the interface catalog."""

    provider: str
    state_contract: str = "robonix/primitive/gripper/state"
    command_contract: str = "robonix/primitive/gripper/move"
    open_contract: str = "robonix/primitive/gripper/open"
    stop_contract: str = "robonix/primitive/gripper/stop"
    info_contract: str = "robonix/primitive/gripper/info"
    state_msg_type: str = "gripper/GripperState"
    state_qos: str = "reliable"
    lerobot_key: str = "gripper.pos"
    range: tuple[float, float] | None = None  # opening width range (m) -> [0,1] normalized
    state_stale_s: float = 2.0

    def requirements(self, component: str) -> list[CapabilityRequirement]:
        return [
            CapabilityRequirement(component, self.provider, self.state_contract, ("ros2",)),
            CapabilityRequirement(component, self.provider, self.command_contract, ("grpc", "mcp")),
        ]


@dataclass
class ImuSpec:
    provider: str
    contract: str = "robonix/primitive/imu/imu"
    msg_type: str = "sensor_msgs/Imu"
    qos: str = "best_effort"
    prefix: str = "imu"
    state_stale_s: float = 2.0

    def observation_keys(self) -> list[str]:
        p = self.prefix
        return [
            f"{p}.acc.x", f"{p}.acc.y", f"{p}.acc.z",
            f"{p}.gyro.x", f"{p}.gyro.y", f"{p}.gyro.z",
            f"{p}.quat.x", f"{p}.quat.y", f"{p}.quat.z", f"{p}.quat.w",
        ]

    def requirements(self, component: str) -> list[CapabilityRequirement]:
        return [CapabilityRequirement(component, self.provider, self.contract, ("ros2",))]


ComponentSpec = BaseVelocitySpec | ArmSpec | GripperSpec | ImuSpec


@dataclass
class Profile:
    path: Path
    embodiment: str
    transport: Ros2Transport
    description: str = ""
    components: dict[str, ComponentSpec] = field(default_factory=dict)
    cameras: dict[str, CameraSpec] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)

    def required_contracts(self) -> list[CapabilityRequirement]:
        """All (component, provider, contract) requirements declared by this profile."""
        out: list[CapabilityRequirement] = []
        for component_name, spec in self.components.items():
            out.extend(spec.requirements(component_name))
        for cam in self.cameras.values():
            out.extend(cam.requirements())
        return out


# ---------------------------------------------------------------------------
# Parsing / validation
# ---------------------------------------------------------------------------


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping or mapping[key] in (None, ""):
        raise ProfileError(f"{where}: missing required field '{key}'")
    return mapping[key]


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


def _opt_int(value: Any) -> int | None:
    return None if value is None else int(value)


def _parse_limits(value: Any, where: str) -> tuple[float, float] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ProfileError(f"{where}: limits must be [low, high]")
    lo, hi = float(value[0]), float(value[1])
    if lo > hi:
        raise ProfileError(f"{where}: limits [{lo}, {hi}] are reversed")
    return (lo, hi)


def _check_unit(unit: str, dimension: str, where: str) -> str:
    try:
        unit_factor(unit, dimension)
    except Exception as exc:  # noqa: BLE001
        raise ProfileError(f"{where}: {exc}") from exc
    return normalize_unit(unit)


def _parse_base_velocity(raw: dict[str, Any], where: str, cls: type[BaseVelocitySpec]) -> BaseVelocitySpec:
    limits = raw.get("limits", {}) or {}
    if not isinstance(limits, dict):
        raise ProfileError(f"{where}: limits must be a mapping")
    spec_cls = cls
    spec = spec_cls(
        provider=str(_require(raw, "provider", where)),
        odom_msg_type=str(raw.get("odom_msg_type", "nav_msgs/Odometry")),
        twist_msg_type=str(raw.get("twist_msg_type", "geometry_msgs/Twist")),
        odom_qos=str(raw.get("odom_qos", "reliable")),
        twist_qos=str(raw.get("twist_qos", "reliable")),
        max_linear_vel=float(limits.get("max_linear_vel", 0.4)),
        max_linear_y_vel=float(limits.get("max_linear_y_vel", 0.0)),
        max_angular_vel=float(limits.get("max_angular_vel", 0.8)),
        state_stale_s=float(raw.get("state_stale_s", 2.0)),
    )
    for key in (
        "odom_contract", "twist_in_contract", "move_contract",
        "posture_contract", "get_posture_contract",
    ):
        if key in raw:
            val = raw[key]
            setattr(spec, key, None if val is None else str(val))
    if spec.max_linear_vel <= 0 or spec.max_angular_vel <= 0 or spec.max_linear_y_vel < 0:
        raise ProfileError(f"{where}: velocity limits must be positive (linear_y may be zero)")
    return spec


def _parse_arm(raw: dict[str, Any], where: str) -> ArmSpec:
    provider = str(_require(raw, "provider", where))
    action_mode = str(raw.get("action_mode", "joint_position"))
    if action_mode not in ("joint_position", "end_pose"):
        raise ProfileError(
            f"{where}: action_mode={action_mode!r} is not supported "
            f"(expected 'joint_position' or 'end_pose')"
        )
    default_unit = _check_unit(str(raw.get("unit", "rad")), "angle", where)
    default_max_rel = _opt_float(raw.get("max_relative_target"))
    if default_max_rel is not None and default_max_rel <= 0:
        raise ProfileError(f"{where}: max_relative_target must be positive")

    joints: list[JointSpec] = []
    joints_raw = raw.get("joints")
    names = raw.get("names")

    if joints_raw is not None:
        if not isinstance(joints_raw, list) or not joints_raw:
            raise ProfileError(f"{where}: 'joints' must be a non-empty list")
        for i, item in enumerate(joints_raw):
            jw = f"{where}.joints[{i}]"
            if isinstance(item, str):
                item = {"name": item}
            if not isinstance(item, dict):
                raise ProfileError(f"{jw}: joint entry must be a string or mapping")
            pname = item.get("provider_name") or item.get("name")
            if not pname:
                raise ProfileError(f"{jw}: joint needs 'name' or 'provider_name'")
            lkey = item.get("lerobot_key") or item.get("key") or f"{pname}.pos"
            junit = _check_unit(str(item.get("unit", default_unit)), "angle", jw)
            jmax = _opt_float(item.get("max_relative"))
            if jmax is not None and jmax <= 0:
                raise ProfileError(f"{jw}: max_relative must be positive")
            joints.append(
                JointSpec(
                    lerobot_key=str(lkey),
                    provider_name=str(pname),
                    unit=junit,
                    scale=float(item.get("scale", 1.0)),
                    offset=float(item.get("offset", 0.0)),
                    limits=_parse_limits(item.get("limits"), jw),
                    max_relative=jmax,
                    provider_index=_opt_int(item.get("provider_index")),
                )
            )
    elif names is not None:
        if not isinstance(names, list) or not names:
            raise ProfileError(f"{where}: 'names' must be a non-empty list")
        limits_list = raw.get("limits", raw.get("joint_limits"))
        if limits_list is not None and (not isinstance(limits_list, list) or len(limits_list) != len(names)):
            raise ProfileError(f"{where}: 'limits' must be a list with one [low, high] per joint name")
        provider_order = raw.get("provider_order")
        index_map: dict[str, int] = {}
        if provider_order is not None:
            if not isinstance(provider_order, list) or len(provider_order) != len(names):
                raise ProfileError(f"{where}: 'provider_order' must list the same joints as 'names'")
            if set(map(str, provider_order)) != set(map(str, names)):
                raise ProfileError(f"{where}: 'provider_order' must contain exactly the joints in 'names'")
            index_map = {str(n): i for i, n in enumerate(provider_order)}
        for i, name in enumerate(names):
            lim = limits_list[i] if limits_list is not None else None
            joints.append(
                JointSpec(
                    lerobot_key=f"{name}.pos",
                    provider_name=str(name),
                    unit=default_unit,
                    limits=_parse_limits(lim, f"{where}.limits[{i}]"),
                    max_relative=default_max_rel,
                    provider_index=index_map.get(str(name)),
                )
            )
    elif action_mode == "joint_position":
        raise ProfileError(f"{where}: arm requires 'joints' or 'names' for joint_position mode")
    # end_pose mode needs no joint list; joints are optional metadata if provided.

    keys = [j.lerobot_key for j in joints]
    if len(set(keys)) != len(keys):
        dupes = sorted({k for k in keys if keys.count(k) > 1})
        raise ProfileError(f"{where}: duplicate lerobot_key(s) {dupes}")
    pnames = [j.provider_name for j in joints]
    if len(set(pnames)) != len(pnames):
        dupes = sorted({n for n in pnames if pnames.count(n) > 1})
        raise ProfileError(f"{where}: duplicate provider joint name(s) {dupes}")

    pose_prefix = str(raw.get("pose_prefix", "ee"))
    if not pose_prefix.strip():
        raise ProfileError(f"{where}: pose_prefix must be non-empty")
    pose_limits: dict[str, tuple[float, float]] | None = None
    pose_limits_raw = raw.get("pose_limits")
    if pose_limits_raw is not None:
        if not isinstance(pose_limits_raw, dict):
            raise ProfileError(f"{where}: pose_limits must map x/y/z to [low, high]")
        unknown = sorted(set(pose_limits_raw) - {"x", "y", "z"})
        if unknown:
            raise ProfileError(f"{where}: pose_limits axes must be in x/y/z, got {unknown}")
        pose_limits = {}
        for axis, lim_raw in pose_limits_raw.items():
            lim = _parse_limits(lim_raw, f"{where}.pose_limits.{axis}")
            if lim is None:
                raise ProfileError(f"{where}.pose_limits.{axis}: expected [low, high]")
            pose_limits[str(axis)] = lim

    control_freq = _opt_float(raw.get("control_freq"))
    if control_freq is not None and control_freq <= 0:
        raise ProfileError(f"{where}: control_freq must be positive")

    return ArmSpec(
        provider=provider,
        state_contract=str(raw.get("state_contract", "robonix/primitive/arm/joint_states")),
        command_contract=str(raw.get("command_contract", "robonix/primitive/arm/joint_command")),
        state_msg_type=str(raw.get("state_msg_type", "sensor_msgs/JointState")),
        command_msg_type=str(raw.get("command_msg_type", "sensor_msgs/JointState")),
        state_qos=str(raw.get("state_qos", "reliable")),
        command_qos=str(raw.get("command_qos", "reliable")),
        joints=joints,
        action_mode=action_mode,
        max_relative_target=default_max_rel,
        control_freq=control_freq,
        state_stale_s=float(raw.get("state_stale_s", 2.0)),
        end_pose_contract=str(raw.get("end_pose_contract", "robonix/primitive/arm/end_pose")),
        pos_command_contract=str(raw.get("pos_command_contract", "robonix/primitive/arm/pos_command")),
        pose_msg_type=str(raw.get("pose_msg_type", "geometry_msgs/Pose")),
        end_pose_qos=str(raw.get("end_pose_qos", "reliable")),
        pos_command_qos=str(raw.get("pos_command_qos", "reliable")),
        pose_prefix=pose_prefix,
        pose_limits=pose_limits,
    )


def _parse_gripper(raw: dict[str, Any], where: str) -> GripperSpec:
    provider = str(_require(raw, "provider", where))
    range_raw = raw.get("range")
    range_: tuple[float, float] | None = None
    if range_raw is not None:
        range_ = _parse_limits(range_raw, where)
        assert range_ is not None
        if range_[0] < 0 or range_[0] >= range_[1]:
            raise ProfileError(f"{where}: range must be [min, max] with 0 <= min < max (meters)")
    return GripperSpec(
        provider=provider,
        state_contract=str(raw.get("state_contract", "robonix/primitive/gripper/state")),
        command_contract=str(raw.get("command_contract", "robonix/primitive/gripper/move")),
        open_contract=str(raw.get("open_contract", "robonix/primitive/gripper/open")),
        stop_contract=str(raw.get("stop_contract", "robonix/primitive/gripper/stop")),
        info_contract=str(raw.get("info_contract", "robonix/primitive/gripper/info")),
        state_msg_type=str(raw.get("state_msg_type", "gripper/GripperState")),
        state_qos=str(raw.get("state_qos", "reliable")),
        lerobot_key=str(raw.get("lerobot_key", "gripper.pos")),
        range=range_,
        state_stale_s=float(raw.get("state_stale_s", 2.0)),
    )


def _parse_imu(raw: dict[str, Any], where: str) -> ImuSpec:
    return ImuSpec(
        provider=str(_require(raw, "provider", where)),
        contract=str(raw.get("contract", "robonix/primitive/imu/imu")),
        msg_type=str(raw.get("msg_type", "sensor_msgs/Imu")),
        qos=str(raw.get("qos", "best_effort")),
        prefix=str(raw.get("prefix", "imu")),
        state_stale_s=float(raw.get("state_stale_s", 2.0)),
    )


def load_profile(path: str | Path) -> Profile:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise ProfileError(f"profile not found: {path}")
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ProfileError(f"{path}: profile must be a YAML mapping")
    if raw.get("profile_version") != 1:
        raise ProfileError(f"{path}: unsupported profile_version={raw.get('profile_version')!r} (expected 1)")

    embodiment = _require(raw, "embodiment", str(path))

    tr_raw = raw.get("transport", {})
    ros2 = tr_raw.get("ros2", {}) if isinstance(tr_raw, dict) else {}
    if not isinstance(ros2, dict):
        raise ProfileError(f"{path}: transport.ros2 must be a mapping")
    backend = str(ros2.get("backend", "docker_exec"))
    if backend not in ("docker_exec", "local_subprocess", "ssh"):
        raise ProfileError(
            f"{path}: transport.ros2.backend={backend!r} is not supported "
            f"(expected 'docker_exec', 'local_subprocess' or 'ssh')"
        )
    if backend == "docker_exec":
        container = str(_require(ros2, "container", f"{path}: transport.ros2"))
    else:
        container = str(ros2.get("container", "") or "")
    host = str(ros2.get("host", "") or "")
    user = str(ros2.get("user", "") or "")
    if backend == "ssh":
        host = str(_require(ros2, "host", f"{path}: transport.ros2"))
        user = str(_require(ros2, "user", f"{path}: transport.ros2"))
    ssh_port = int(ros2.get("port", 22))
    if ssh_port <= 0 or ssh_port > 65535:
        raise ProfileError(f"{path}: transport.ros2.port must be 1..65535")
    env_raw = ros2.get("env") or {}
    if not isinstance(env_raw, dict):
        raise ProfileError(f"{path}: transport.ros2.env must be a mapping of KEY: value")
    env = {str(k): str(v) for k, v in env_raw.items()}

    grpc_cfg = tr_raw.get("grpc", {}) if isinstance(tr_raw, dict) else {}
    mcp_cfg = tr_raw.get("mcp", {}) if isinstance(tr_raw, dict) else {}
    if not isinstance(grpc_cfg, dict) or not isinstance(mcp_cfg, dict):
        raise ProfileError(f"{path}: transport.grpc / transport.mcp must be mappings")
    grpc_timeout_s = float(grpc_cfg.get("timeout_s", 5.0))
    mcp_timeout_s = float(mcp_cfg.get("timeout_s", 5.0))
    mcp_enabled = bool(mcp_cfg.get("enabled", True))
    if grpc_timeout_s <= 0 or mcp_timeout_s <= 0:
        raise ProfileError(f"{path}: transport rpc timeouts must be positive")

    transport = Ros2Transport(
        container=container,
        setup=str(ros2.get("setup", "/opt/ros/humble/setup.bash")),
        backend=backend,
        python=str(ros2.get("python", "python3")),
        env=env,
        grpc_timeout_s=grpc_timeout_s,
        mcp_timeout_s=mcp_timeout_s,
        mcp_enabled=mcp_enabled,
        host=host,
        user=user,
        port=ssh_port,
        identity_file=str(ros2.get("identity_file", "") or ""),
        control_path=str(ros2.get("control_path", "") or ""),
    )

    profile = Profile(
        path=path,
        embodiment=str(embodiment),
        transport=transport,
        description=str(raw.get("description", "")),
        raw=raw,
    )

    components_raw = raw.get("components") or {}
    if not isinstance(components_raw, dict):
        raise ProfileError(f"{path}: 'components' must be a mapping")
    for comp_name, comp_raw in components_raw.items():
        where = f"{path}: components.{comp_name}"
        if comp_name not in KNOWN_COMPONENTS:
            raise ProfileError(
                f"{where}: unknown component {comp_name!r}; supported: {list(KNOWN_COMPONENTS)}"
            )
        if not isinstance(comp_raw, dict):
            raise ProfileError(f"{where}: must be a mapping")
        if comp_name == "chassis":
            profile.components[comp_name] = _parse_base_velocity(comp_raw, where, ChassisSpec)
        elif comp_name == "quadruped":
            profile.components[comp_name] = _parse_base_velocity(comp_raw, where, QuadrupedSpec)
        elif comp_name == "arm":
            profile.components[comp_name] = _parse_arm(comp_raw, where)
        elif comp_name == "gripper":
            profile.components[comp_name] = _parse_gripper(comp_raw, where)
        elif comp_name == "imu":
            profile.components[comp_name] = _parse_imu(comp_raw, where)

    cameras = raw.get("cameras") or {}
    if not isinstance(cameras, dict):
        raise ProfileError(f"{path}: 'cameras' must be a mapping")
    for cam_name, cam_raw in cameras.items():
        if not isinstance(cam_raw, dict):
            raise ProfileError(f"{path}: cameras.{cam_name} must be a mapping")
        where = f"{path}: cameras.{cam_name}"
        for key in ("fps", "width", "height"):
            if cam_raw.get(key) is None:
                raise ProfileError(f"{where}: '{key}' is required")
        spec = CameraSpec(
            name=str(cam_name),
            provider=str(_require(cam_raw, "provider", where)),
            contract=str(_require(cam_raw, "contract", where)),
            msg_type=str(cam_raw.get("msg_type", "sensor_msgs/Image")),
            qos=str(cam_raw.get("qos", "best_effort")),
            fps=int(cam_raw["fps"]),
            width=int(cam_raw["width"]),
            height=int(cam_raw["height"]),
            max_frame_age_ms=int(cam_raw.get("max_frame_age_ms", 1500)),
            depth_contract=(str(cam_raw["depth_contract"]) if cam_raw.get("depth_contract") else None),
            depth_qos=str(cam_raw.get("depth_qos", "best_effort")),
            intrinsics_contract=(str(cam_raw["intrinsics_contract"]) if cam_raw.get("intrinsics_contract") else None),
            intrinsics_qos=str(cam_raw.get("intrinsics_qos", "latched")),
            extrinsics_contract=(str(cam_raw["extrinsics_contract"]) if cam_raw.get("extrinsics_contract") else None),
            extrinsics_qos=str(cam_raw.get("extrinsics_qos", "latched")),
            snapshot_contract=(str(cam_raw["snapshot_contract"]) if cam_raw.get("snapshot_contract") else None),
            depth_snapshot_contract=(
                str(cam_raw["depth_snapshot_contract"]) if cam_raw.get("depth_snapshot_contract") else None
            ),
        )
        if spec.fps <= 0 or spec.width <= 0 or spec.height <= 0:
            raise ProfileError(f"{where}: fps/width/height must be positive")
        profile.cameras[str(cam_name)] = spec

    if not profile.components and not profile.cameras:
        raise ProfileError(f"{path}: profile declares no components and no cameras")

    return profile
