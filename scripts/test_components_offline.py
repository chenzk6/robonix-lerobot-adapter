#!/usr/bin/env python
"""Offline tests for the generic component layer (no Robonix / ROS / Docker needed).

Exercises profile parsing + component mapping logic with a fake TransportBackend.
Run: ~/lerobot_test/.venv/bin/python ~/lerobot_plugins/scripts/test_components_offline.py
"""

from __future__ import annotations

import base64
import math
import tempfile
from pathlib import Path

from lerobot_robot_robonix import (
    ArmComponent,
    CameraComponent,
    ChassisComponent,
    ComponentError,
    GripperComponent,
    ImuComponent,
    ProfileError,
    QuadrupedComponent,
    TransportBackend,
    load_profile,
)
from lerobot_robot_robonix.components import (
    ActionInterpolator,
    TimeRateLimiter,
    build_components,
    interpolate_action,
)
from lerobot_robot_robonix.transport.base import PublicationHandle, SubscriptionHandle


class FakeSub(SubscriptionHandle):
    def __init__(self, payload):
        self.endpoint = "/fake"
        self.payload = payload  # dict: {"data":..., "seq":int, "age":float}
        self.closed = False

    def latest(self):
        return self.payload["data"], self.payload["seq"], self.payload.get("age", 0.0)

    def wait_for_new(self, after_seq=0, timeout_s=5.0):
        return self.payload["data"], self.payload["seq"]

    def close(self):
        self.closed = True


class FakePub(PublicationHandle):
    def __init__(self, sink):
        self.endpoint = "/fake"
        self.sink = sink
        self.closed = False

    def publish(self, data):
        self.sink.append(data)

    def close(self):
        self.closed = True


class FakeTransport(TransportBackend):
    name = "fake"
    supported_transports = ("ros2", "grpc", "mcp")
    supports_rpc = True

    def __init__(self, msgs=None, rpc_responses=None):
        # msgs: contract_id -> latest payload; rpc_responses: contract_id -> dict
        self.msgs = msgs or {}
        self.rpc_responses = rpc_responses or {}
        self.rpc_calls = []
        self.published = {}  # contract -> [data]
        self.opened_subs = []
        self.opened_pubs = []

    def open_subscription(self, consumer_id, provider_id, contract_id, msg_type, qos="reliable"):
        self.opened_subs.append((consumer_id, provider_id, contract_id, msg_type, qos))
        payload = self.msgs.get(contract_id, {"data": None, "seq": 0, "age": 0.0})
        return FakeSub(payload)

    def open_publication(self, consumer_id, provider_id, contract_id, msg_type, qos="reliable"):
        self.opened_pubs.append((consumer_id, provider_id, contract_id, msg_type, qos))
        return FakePub(self.published.setdefault(contract_id, []))

    def rpc(self, consumer_id, provider_id, contract_id, data):
        self.rpc_calls.append((consumer_id, provider_id, contract_id, dict(data)))
        return self.rpc_responses.get(contract_id, {"ok": True, "message": ""})

    def close(self):
        pass


def write_profile(tmp: Path, body: str) -> Path:
    p = tmp / "profile.yaml"
    p.write_text(body, encoding="utf-8")
    return p


def test_arm_unit_order_limits():
    arm_msg = {
        "kind": "message",
        "msg": {
            "name": ["joint2", "joint1", "joint3"],  # provider order differs from profile
            "position": [90.0, 0.0, 180.0],          # degrees
        },
    }
    tr = FakeTransport(
        msgs={"robonix/primitive/arm/joint_states": {"data": arm_msg, "seq": 1, "age": 0.0}}
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: test_arm
transport: {ros2: {container: fake}}
components:
  arm:
    provider: piper
    unit: deg
    max_relative_target: 0.2
    names: [joint1, joint2, joint3]
    limits: [[-2.0, 2.0], [-2.0, 2.0], [-2.0, 2.0]]
""",
        )
    )
    components = build_components(prof, tr)
    assert len(components) == 1 and isinstance(components[0], ArmComponent)
    arm = components[0]
    assert arm.observation_features == {"joint1.pos": float, "joint2.pos": float, "joint3.pos": float}
    arm.bind("test")
    obs = arm.read_state()
    assert abs(obs["joint1.pos"] - 0.0) < 1e-9
    assert abs(obs["joint2.pos"] - math.pi / 2) < 1e-9  # matched by name, not index
    assert abs(obs["joint3.pos"] - math.pi) < 1e-9

    sent = arm.command({"joint1.pos": 0.15, "joint2.pos": 5.0, "joint3.pos": 0.0})
    # joint2 clipped to limit 2.0, then rate-limited from 1.5708 by 0.2
    assert abs(sent["joint2.pos"] - (math.pi / 2 + 0.2)) < 1e-9
    assert abs(sent["joint1.pos"] - 0.15) < 1e-9
    pub = tr.published["robonix/primitive/arm/joint_command"][-1]
    assert pub["name"] == ["joint1", "joint2", "joint3"]  # published in profile order with names
    assert abs(pub["position"][1] - math.degrees(math.pi / 2 + 0.2)) < 1e-9  # back to provider unit deg
    arm.close()


def test_arm_missing_joint_name_is_explicit():
    arm_msg = {"kind": "message", "msg": {"name": ["joint1"], "position": [0.0]}}
    tr = FakeTransport(
        msgs={"robonix/primitive/arm/joint_states": {"data": arm_msg, "seq": 1, "age": 0.0}}
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: bad_arm
transport: {ros2: {container: fake}}
components:
  arm:
    provider: piper
    names: [joint1, joint2]
""",
        )
    )
    arm = build_components(prof, tr)[0]
    arm.bind("test")
    try:
        arm.read_state()
        raise AssertionError("expected ComponentError for missing joint2")
    except ComponentError as e:
        assert "joint2" in str(e)


def test_arm_provider_index_fallback_when_no_names():
    arm_msg = {"kind": "message", "msg": {"name": [], "position": [1.0, 2.0]}}
    tr = FakeTransport(
        msgs={"robonix/primitive/arm/joint_states": {"data": arm_msg, "seq": 1, "age": 0.0}}
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: unnamed_arm
transport: {ros2: {container: fake}}
components:
  arm:
    provider: piper
    names: [joint1, joint2]
    provider_order: [joint2, joint1]
""",
        )
    )
    arm = build_components(prof, tr)[0]
    arm.bind("test")
    obs = arm.read_state()
    assert obs["joint1.pos"] == 2.0 and obs["joint2.pos"] == 1.0


def test_chassis_and_quadruped_share_component():
    odom_msg = {
        "kind": "message",
        "msg": {
            "pose": {
                "pose": {
                    "position": {"x": 1.0, "y": 2.0, "z": 0.0},
                    "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
                }
            },
            "twist": {"twist": {"linear": {"x": 0.1, "y": 0.0, "z": 0.0}, "angular": {"x": 0.0, "y": 0.0, "z": 0.2}}},
        },
    }
    for comp_name, cls, ns in (
        ("chassis", ChassisComponent, "chassis"),
        ("quadruped", QuadrupedComponent, "quadruped"),
    ):
        tr = FakeTransport(
            msgs={f"robonix/primitive/{ns}/odom": {"data": odom_msg, "seq": 1, "age": 0.0}}
        )
        tmp = Path(tempfile.mkdtemp())
        prof = load_profile(
            write_profile(
                tmp,
                f"""
profile_version: 1
embodiment: test_{comp_name}
transport: {{ros2: {{container: fake}}}}
components:
  {comp_name}:
    provider: base
    limits: {{max_linear_vel: 0.5, max_angular_vel: 0.25}}
""",
            )
        )
        comp = build_components(prof, tr)[0]
        assert isinstance(comp, cls)
        comp.bind("test")
        obs = comp.read_state()
        assert obs["x.pos"] == 1.0 and obs["x.vel"] == 0.1 and obs["theta.vel"] == 0.2
        sent = comp.command({"x.vel": 1.0, "y.vel": 0.0, "theta.vel": -1.0})
        assert sent == {"x.vel": 0.5, "y.vel": 0.0, "theta.vel": -0.25}
        twist = tr.published[f"robonix/primitive/{ns}/twist_in"][-1]
        assert twist["linear"]["x"] == 0.5 and twist["angular"]["z"] == -0.25
        comp.close()


def test_gripper_normalization_and_rejection():
    state_msg = {
        "kind": "message",
        "msg": {"opening_width_valid": True, "opening_width_m": 0.035},
    }
    tr = FakeTransport(
        msgs={"robonix/primitive/gripper/state": {"data": state_msg, "seq": 1, "age": 0.0}},
        rpc_responses={"robonix/primitive/gripper/move": {"ok": False, "message": "out of range"}},
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: test_gripper
transport: {ros2: {container: fake}}
components:
  gripper:
    provider: gripper0
    range: [0.0, 0.07]
""",
        )
    )
    g = build_components(prof, tr)[0]
    assert isinstance(g, GripperComponent)
    g.bind("test")
    assert abs(g.read_state()["gripper.pos"] - 0.5) < 1e-9
    # provider rejects -> ComponentError, not silent success
    try:
        g.command({"gripper.pos": 1.0})
        raise AssertionError("expected ComponentError from ok=false")
    except ComponentError as e:
        assert "out of range" in str(e)
    # verify width conversion was sent in meters before rejection
    _cid, _prov, contract, data = tr.rpc_calls[-1]
    assert contract == "robonix/primitive/gripper/move"
    assert abs(data["opening_width_m"] - 0.07) < 1e-9


def test_gripper_requires_rpc_transport():
    tr = FakeTransport()
    tr.supports_rpc = False
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: gr
transport: {ros2: {container: fake}}
components:
  gripper: {provider: gripper0}
""",
        )
    )
    g = build_components(prof, tr)[0]
    try:
        g.bind("test")
        raise AssertionError("expected ComponentError")
    except ComponentError as e:
        assert "rpc" in str(e).lower()


def test_imu_read_state():
    imu_msg = {
        "kind": "message",
        "msg": {
            "linear_acceleration": {"x": 0.1, "y": 0.2, "z": 9.8},
            "angular_velocity": {"x": 0.01, "y": 0.02, "z": 0.03},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 1.0},
        },
    }
    tr = FakeTransport(msgs={"robonix/primitive/imu/imu": {"data": imu_msg, "seq": 1, "age": 0.0}})
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: imu_bot
transport: {ros2: {container: fake}}
components:
  imu: {provider: imu0}
""",
        )
    )
    imu = build_components(prof, tr)[0]
    assert isinstance(imu, ImuComponent)
    assert imu.action_features == {}
    imu.bind("test")
    obs = imu.read_state()
    assert obs["imu.acc.z"] == 9.8 and obs["imu.gyro.z"] == 0.03 and obs["imu.quat.w"] == 1.0


def _encode_test_jpeg(width: int, height: int):
    import cv2
    import numpy as np

    # BGR solid colour (0, 0, 255) -> expected RGB (255, 0, 0) after decode
    img = np.zeros((height, width, 3), dtype=np.uint8)
    img[:, :] = (0, 0, 255)
    ok, jpg = cv2.imencode(".jpg", img)
    assert ok
    return {
        "kind": "image_jpeg",
        "width": width,
        "height": height,
        "encoding": "bgr8",
        "image_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
    }


def test_camera_component_via_transport():
    frame_data = _encode_test_jpeg(8, 6)
    tr = FakeTransport(
        msgs={"robonix/primitive/camera/rgb": {"data": frame_data, "seq": 1, "age": 0.0}}
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: cam_bot
transport: {ros2: {container: fake}}
components:
  imu: {provider: imu0}
cameras:
  head:
    provider: cam0
    contract: robonix/primitive/camera/rgb
    fps: 5
    width: 8
    height: 6
    max_frame_age_ms: 500
""",
        )
    )
    comps = build_components(prof, tr)
    cams = [c for c in comps if isinstance(c, CameraComponent)]
    assert len(cams) == 1
    cam = cams[0]
    assert cam.observation_features == {"head": (6, 8, 3)}
    assert cam.action_features == {}
    # Camera must go through the transport backend (no direct bridge/Atlas calls)
    cam.bind("test")
    assert tr.opened_subs[-1][0] == "test"
    assert tr.opened_subs[-1][2] == "robonix/primitive/camera/rgb"
    obs = cam.read_state()
    assert set(obs) == {"head"}
    frame = obs["head"]
    assert frame.shape == (6, 8, 3) and frame.dtype.name == "uint8"
    # RGB decode check: strongly red
    assert frame[3, 4, 0] > 200 and frame[3, 4, 1] < 80 and frame[3, 4, 2] < 80
    cam.close()


def test_camera_stale_frame_raises():
    frame_data = _encode_test_jpeg(8, 6)
    tr = FakeTransport(
        msgs={"robonix/primitive/camera/rgb": {"data": frame_data, "seq": 1, "age": 5.0}}
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: stale_cam
transport: {ros2: {container: fake}}
cameras:
  head:
    provider: cam0
    contract: robonix/primitive/camera/rgb
    fps: 5
    width: 8
    height: 6
    max_frame_age_ms: 100
""",
        )
    )
    cam = [c for c in build_components(prof, tr) if isinstance(c, CameraComponent)][0]
    cam.bind("test")  # warmup ignores age
    try:
        cam.read_state()
        raise AssertionError("expected TimeoutError for stale frame")
    except TimeoutError as e:
        assert "old" in str(e)


def test_arm_end_pose_mode():
    pose_msg = {
        "kind": "message",
        "msg": {
            "position": {"x": 0.3, "y": 0.0, "z": 0.25},
            "orientation": {"x": 0.0, "y": 0.0, "z": 0.0, "w": 2.0},  # non-unit on purpose
        },
    }
    tr = FakeTransport(
        msgs={"robonix/primitive/arm/end_pose": {"data": pose_msg, "seq": 1, "age": 0.0}}
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: pose_arm
transport: {ros2: {container: fake}}
components:
  arm:
    provider: piper
    action_mode: end_pose
    max_relative_target: 0.05
    pose_limits: {x: [-0.5, 0.5], z: [0.0, 1.0]}
""",
        )
    )
    arm = build_components(prof, tr)[0]
    assert isinstance(arm, ArmComponent)
    keys = ["ee.x", "ee.y", "ee.z", "ee.qx", "ee.qy", "ee.qz", "ee.qw"]
    assert list(arm.observation_features) == keys
    assert list(arm.action_features) == keys
    arm.bind("test")
    assert tr.opened_subs[-1][2] == "robonix/primitive/arm/end_pose"
    assert tr.opened_pubs[-1][2] == "robonix/primitive/arm/pos_command"
    obs = arm.read_state()
    assert obs["ee.x"] == 0.3 and obs["ee.z"] == 0.25
    # command: x clamps to 0.5 then rate-limits from 0.3 by 0.05 -> 0.35;
    # z target 0.5 is within limit [0,1] and rate-limits from 0.25 by 0.05 -> 0.30
    sent = arm.command(
        {"ee.x": 2.0, "ee.y": 0.0, "ee.z": 0.5, "ee.qx": 0.0, "ee.qy": 0.0, "ee.qz": 0.0, "ee.qw": 4.0}
    )
    assert abs(sent["ee.x"] - 0.35) < 1e-9
    assert abs(sent["ee.z"] - 0.30) < 1e-9
    assert abs(sent["ee.qw"] - 1.0) < 1e-9  # normalized
    pub = tr.published["robonix/primitive/arm/pos_command"][-1]
    assert abs(pub["position"]["x"] - 0.35) < 1e-9
    assert pub["orientation"]["w"] == 1.0
    # missing key is explicit
    try:
        arm.command({"ee.x": 0.3})
        raise AssertionError("expected KeyError")
    except KeyError:
        pass
    arm.close()


def test_time_rate_limiter():
    lim = TimeRateLimiter(control_freq=10.0)  # nominal step 0.1s
    assert lim.step_scale(now=100.0) == 1.0  # first tick
    assert abs(lim.step_scale(now=100.2) - 2.0) < 1e-6  # dt 0.2s = 2 steps
    assert lim.step_scale(now=110.0) == TimeRateLimiter.MAX_STEPS  # huge dt clamped
    assert lim.step_scale(now=110.001) == TimeRateLimiter.MIN_STEPS  # tiny dt clamped
    free = TimeRateLimiter(None)
    assert free.step_scale(now=1.0) == 1.0 and free.step_scale(now=99.0) == 1.0


def test_interpolation_helpers():
    start = {"a": 0.0, "b": 10.0}
    target = {"a": 2.0, "b": 20.0}
    mid = interpolate_action(start, target, 0.5)
    assert mid == {"a": 1.0, "b": 15.0}
    interp = ActionInterpolator(control_freq=10.0)
    interp.set_target(start, now=0.0)
    interp.set_target(target, now=0.0, duration_s=1.0)
    assert interp.sample(now=0.5) == {"a": 1.0, "b": 15.0}
    assert interp.sample(now=2.0) == {"a": 2.0, "b": 20.0}


def test_profile_templates_load():
    templates = sorted(
        (Path(__file__).resolve().parent.parent / "profiles" / "templates").glob("*.yaml")
    )
    assert templates, "expected profile templates to exist"
    for path in templates:
        prof = load_profile(path)
        assert prof.embodiment
        assert prof.components or prof.cameras
    print(f"  loaded {len(templates)} templates")


def test_local_subprocess_transport_profile():
    from lerobot_robot_robonix import build_transport

    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: native_bot
transport:
  ros2:
    backend: local_subprocess
    setup: /opt/ros/humble/setup.bash
    python: /usr/bin/python3.10
    env:
      RMW_IMPLEMENTATION: rmw_zenoh_cpp
      ROS_DOMAIN_ID: "0"
  grpc:
    timeout_s: 3.5
  mcp:
    timeout_s: 4.5
    enabled: true
cameras:
  head:
    provider: cam0
    contract: robonix/primitive/camera/rgb
    fps: 10
    width: 8
    height: 6
""",
        )
    )
    assert prof.transport.backend == "local_subprocess"
    assert prof.transport.container == ""
    assert prof.transport.python == "/usr/bin/python3.10"
    tr = build_transport(prof.transport)
    assert prof.transport.env == {"RMW_IMPLEMENTATION": "rmw_zenoh_cpp", "ROS_DOMAIN_ID": "0"}
    assert prof.transport.grpc_timeout_s == 3.5 and prof.transport.mcp_timeout_s == 4.5
    tr = build_transport(prof.transport)
    assert tr.name == "ros2_local_subprocess"
    assert tr.supported_transports == ("ros2", "grpc", "mcp")
    assert tr.supports_rpc is True
    assert tr.env == {"RMW_IMPLEMENTATION": "rmw_zenoh_cpp", "ROS_DOMAIN_ID": "0"}
    assert tr.grpc_timeout_s == 3.5 and tr.mcp_timeout_s == 4.5
    # bridge launch command exports env vars before exec
    from lerobot_robot_robonix.ros2_bridge import RosBridge
    br = RosBridge(backend="local_subprocess", setup="/opt/ros/humble/setup.bash",
                   python="/usr/bin/python3.10", env=prof.transport.env)
    cmd = br._launch_command()
    shell = cmd[-1]
    assert "export RMW_IMPLEMENTATION=rmw_zenoh_cpp;" in shell
    assert "export ROS_DOMAIN_ID=0;" in shell
    assert "exec /usr/bin/python3.10 -u" in shell
    # mcp disabled => not advertised
    prof.transport.mcp_enabled = False
    tr_no_mcp = build_transport(prof.transport)
    assert tr_no_mcp.supported_transports == ("ros2", "grpc")
    # unsupported backend must be rejected at parse time
    try:
        load_profile(
            write_profile(
                tmp,
                """
profile_version: 1
embodiment: bad_transport
transport: {ros2: {backend: carrier_pigeon, container: x}}
components:
  imu: {provider: imu0}
""",
            )
        )
        raise AssertionError("expected ProfileError for unsupported backend")
    except ProfileError:
        pass
    # docker_exec without container must be rejected
    try:
        load_profile(
            write_profile(
                tmp,
                """
profile_version: 1
embodiment: missing_container
transport: {ros2: {backend: docker_exec}}
components:
  imu: {provider: imu0}
""",
            )
        )
        raise AssertionError("expected ProfileError for missing container")
    except ProfileError:
        pass


def test_camera_depth_metadata_and_snapshot():
    import numpy as np

    rgb_payload = _encode_test_jpeg(8, 6)
    depth = np.full((6, 8), 1.5, dtype="<f4")
    depth_payload = {
        "kind": "depth_raw",
        "encoding": "32FC1",
        "width": 8,
        "height": 6,
        "data_b64": base64.b64encode(depth.tobytes()).decode("ascii"),
    }
    intrinsics_msg = {
        "kind": "message",
        "msg": {"width": 8, "height": 6, "k": [10.0, 0.0, 4.0, 0.0, 10.0, 3.0, 0.0, 0.0, 1.0]},
    }
    extrinsics_msg = {
        "kind": "message",
        "msg": {"header": {"frame_id": "base_link"}, "child_frame_id": "cam_optical", "transform": {}},
    }
    snap_rgb = np.zeros((6, 8, 3), dtype=np.uint8)
    snap_rgb[:, :] = (10, 20, 30)
    snapshot_resp = {
        "image": {
            "width": 8,
            "height": 6,
            "encoding": "rgb8",
            "data": base64.b64encode(snap_rgb.tobytes()).decode("ascii"),
        }
    }
    import cv2
    gray = np.full((6, 8), 123, dtype=np.uint8)
    ok, gray_jpg = cv2.imencode(".jpg", gray)
    assert ok
    depth_snapshot_resp = {
        "image": {
            "width": 8,
            "height": 6,
            "encoding": "jpeg",
            "data": base64.b64encode(gray_jpg.tobytes()).decode("ascii"),
        }
    }
    tr = FakeTransport(
        msgs={
            "robonix/primitive/camera/rgb": {"data": rgb_payload, "seq": 1, "age": 0.0},
            "robonix/primitive/camera/depth": {"data": depth_payload, "seq": 1, "age": 0.0},
            "robonix/primitive/camera/intrinsics": {"data": intrinsics_msg, "seq": 1, "age": 0.0},
            "robonix/primitive/camera/extrinsics": {"data": extrinsics_msg, "seq": 1, "age": 0.0},
        },
        rpc_responses={
            "robonix/primitive/camera/snapshot": snapshot_resp,
            "robonix/primitive/camera/depth_snapshot": depth_snapshot_resp,
        },
    )
    tmp = Path(tempfile.mkdtemp())
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: cam_full
transport: {ros2: {container: fake}}
cameras:
  head:
    provider: cam0
    contract: robonix/primitive/camera/rgb
    fps: 5
    width: 8
    height: 6
    depth_contract: robonix/primitive/camera/depth
    intrinsics_contract: robonix/primitive/camera/intrinsics
    extrinsics_contract: robonix/primitive/camera/extrinsics
    snapshot_contract: robonix/primitive/camera/snapshot
    depth_snapshot_contract: robonix/primitive/camera/depth_snapshot
""",
        )
    )
    cam = [c for c in build_components(prof, tr) if isinstance(c, CameraComponent)][0]
    assert cam.observation_features == {"head": (6, 8, 3), "head_depth": (6, 8, 1)}
    cam.bind("test")
    contracts = [c[2] for c in tr.opened_subs]
    assert contracts == [
        "robonix/primitive/camera/rgb",
        "robonix/primitive/camera/depth",
        "robonix/primitive/camera/intrinsics",
        "robonix/primitive/camera/extrinsics",
    ]
    assert cam.intrinsics is not None and cam.intrinsics["width"] == 8
    assert cam.extrinsics is not None and cam.extrinsics["child_frame_id"] == "cam_optical"
    obs = cam.read_state()
    assert set(obs) == {"head", "head_depth"}
    assert obs["head"].shape == (6, 8, 3)
    assert obs["head_depth"].shape == (6, 8, 1) and obs["head_depth"].dtype == np.float32
    assert float(obs["head_depth"][0, 0, 0]) == 1.5
    snap = cam.snapshot()
    assert snap.shape == (6, 8, 3)
    assert tuple(snap[0, 0]) == (10, 20, 30)
    dsnap = cam.depth_snapshot()
    assert dsnap.shape == (6, 8, 1) and dsnap.dtype == np.uint8
    assert abs(int(dsnap[0, 0, 0]) - 123) <= 8  # JPEG tolerance
    cam.close()


def test_chassis_move_and_quadruped_posture_rpc():
    tmp = Path(tempfile.mkdtemp())

    # chassis/move rpc
    tr = FakeTransport(rpc_responses={"robonix/primitive/chassis/move": {"status": {"data": "ok"}}})
    prof = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: move_bot
transport: {ros2: {container: fake}}
components:
  chassis: {provider: base0}
""",
        )
    )
    chassis = build_components(prof, tr)[0]
    chassis.bind("test")
    resp = chassis.move(linear_x=0.1, duration_sec=0.2)
    assert resp == {"status": {"data": "ok"}}
    cid, prov, contract, data = tr.rpc_calls[-1]
    assert contract == "robonix/primitive/chassis/move"
    assert data["command"]["linear_x"] == 0.1 and data["command"]["duration_sec"] == 0.2

    # Lite3-style chassis posture/get_posture contracts (optional profile fields)
    tr3 = FakeTransport(
        rpc_responses={
            "robonix/primitive/chassis/posture": {"success": True, "message": "accepted"},
            "robonix/primitive/chassis/get_posture": {"posture": "standing", "available": True},
        }
    )
    prof3 = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: lite3_like
transport: {ros2: {container: fake}}
components:
  chassis:
    provider: lite3_quadruped
    posture_contract: robonix/primitive/chassis/posture
    get_posture_contract: robonix/primitive/chassis/get_posture
""",
        )
    )
    chassis3 = build_components(prof3, tr3)[0]
    chassis3.bind("test")
    assert chassis3.set_posture("stand")["success"] is True
    assert tr3.rpc_calls[-1][2] == "robonix/primitive/chassis/posture"
    assert tr3.rpc_calls[-1][3] == {"posture_name": "stand"}
    assert chassis3.get_posture()["posture"] == "standing"
    assert tr3.rpc_calls[-1][2] == "robonix/primitive/chassis/get_posture"

    # quadruped/move + quadruped/posture rpc
    tr2 = FakeTransport(
        rpc_responses={"robonix/primitive/quadruped/posture": {"success": True, "message": "ok"}}
    )
    prof2 = load_profile(
        write_profile(
            tmp,
            """
profile_version: 1
embodiment: quad_bot
transport: {ros2: {container: fake}}
components:
  quadruped: {provider: quad0}
""",
        )
    )
    quad = build_components(prof2, tr2)[0]
    quad.bind("test")
    quad.move(forward_m=0.2)
    assert tr2.rpc_calls[-1][2] == "robonix/primitive/quadruped/move"
    assert tr2.rpc_calls[-1][3]["command"]["forward_m"] == 0.2
    quad.set_posture("stand")
    assert tr2.rpc_calls[-1][2] == "robonix/primitive/quadruped/posture"
    assert tr2.rpc_calls[-1][3] == {"posture_name": "stand"}


def test_mcp_rpc_client_mock_http():
    """Test the Streamable-HTTP MCP client against a tiny local mock server."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from lerobot_robot_robonix.transport.mcp_rpc import McpRpcClient

    state = {"initialize": 0, "initialized": 0, "calls": [], "session": "sess-123"}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            method = body.get("method")
            if method == "initialize":
                state["initialize"] += 1
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Mcp-Session-Id", state["session"])
                self.end_headers()
                payload = {"jsonrpc": "2.0", "id": body.get("id"),
                           "result": {"protocolVersion": "2025-03-26", "capabilities": {},
                                      "serverInfo": {"name": "mock", "version": "1"}}}
                self.wfile.write(f"event: message\ndata: {json.dumps(payload)}\n\n".encode())
                return
            if method == "notifications/initialized":
                state["initialized"] += 1
                assert self.headers.get("Mcp-Session-Id") == state["session"]
                self.send_response(202)
                self.end_headers()
                return
            if method == "tools/call":
                assert self.headers.get("Mcp-Session-Id") == state["session"]
                state["calls"].append(body.get("params"))
                result_payload = {"jsonrpc": "2.0", "id": body.get("id"),
                                  "result": {"content": [{"type": "text", "text": json.dumps({"posture": "standing"})}]}}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps(result_payload).encode())
                return
            self.send_response(400)
            self.end_headers()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        client = McpRpcClient(timeout_s=3.0)
        endpoint = f"http://127.0.0.1:{port}/mcp/"
        r1 = client.call_tool(endpoint, "get_posture", {})
        assert r1 == {"posture": "standing"}
        assert state["initialize"] == 1 and state["initialized"] == 1
        r2 = client.call_tool(endpoint, "get_posture", {"a": 1})
        assert r2 == {"posture": "standing"}
        assert state["initialize"] == 1  # session reused
        assert state["calls"][0]["name"] == "get_posture"
        assert state["calls"][1]["arguments"] == {"a": 1}
        client.close()
    finally:
        server.shutdown()
        server.server_close()


def test_profile_validation_errors():
    tmp = Path(tempfile.mkdtemp())
    cases = [
        ("unknown component", "lidar"),
        ("bad action mode", "arm:\n    provider: p\n    action_mode: cartesian\n    names: [j1]"),
        ("bad unit", "arm:\n    provider: p\n    unit: m\n    names: [j1]"),
    ]
    for label, comp in cases:
        body = f"""
profile_version: 1
embodiment: bad
transport: {{ros2: {{container: fake}}}}
components:
  {comp}
"""
        try:
            load_profile(write_profile(tmp, body))
            raise AssertionError(f"{label}: expected ProfileError")
        except ProfileError:
            pass


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for t in tests:
        t()
        print(f"[ok] {t.__name__}")
    print(f"[ok] {len(tests)} offline component tests passed")
