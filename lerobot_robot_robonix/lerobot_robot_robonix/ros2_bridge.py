"""Parent-side client for the ROS 2 bridge.

LeRobot runs under Python 3.12 while ROS 2 (e.g. Humble) may only be available
to a different Python interpreter or inside a container. This module launches
`ros2_bridge_script.py` in an environment that can `import rclpy` and speaks
newline-delimited JSON with it, exposing subscribe / publish / latest message
primitives to the adapter components and cameras.

Supported launch backends:
  - ``docker_exec``      : install the script into a container and run it via
                           `docker exec -i` (Webots simulation setup).
  - ``local_subprocess`` : write the script to a local cache file and run it
                           with a local ROS-capable Python interpreter (real
                           robot host running natively).
"""

from __future__ import annotations

import atexit
import base64
import json
import logging
import shlex
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

_SCRIPT_PATH = Path(__file__).with_name("ros2_bridge_script.py")
_CONTAINER_SCRIPT = "/tmp/robonix_lerobot/ros2_bridge.py"
_LOCAL_SCRIPT_DIR = Path.home() / ".cache" / "robonix_lerobot_bridge"
_LOCAL_SCRIPT = _LOCAL_SCRIPT_DIR / "ros2_bridge_script.py"

_BRIDGES: dict[tuple, "RosBridge"] = {}
_BRIDGES_LOCK = threading.Lock()


class RosBridgeError(RuntimeError):
    pass


class RosBridge:
    """One bridge process per (backend, container, setup, python) tuple."""

    def __init__(
        self,
        backend: str = "docker_exec",
        container: str = "",
        setup: str = "/opt/ros/humble/setup.bash",
        python: str = "python3",
        env: dict[str, str] | None = None,
        host: str = "",
        user: str = "",
        port: int = 22,
        identity_file: str = "",
        control_path: str = "",
    ) -> None:
        self.backend = backend
        self.container = container
        self.setup = setup
        self.python = python
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.host = host
        self.user = user
        self.port = int(port)
        self.identity_file = identity_file
        self.control_path = control_path
        self._proc: subprocess.Popen[str] | None = None
        self._reader: threading.Thread | None = None
        self._ready = threading.Event()
        self._closed = False

        self._cond = threading.Condition()
        self._latest: dict[str, tuple[dict[str, Any], int, float]] = {}
        self._seq: dict[str, int] = {}
        self._acks: dict[tuple[str, str], threading.Event] = {}
        self._errors: dict[str, list[str]] = {}

    @property
    def label(self) -> str:
        if self.backend == "docker_exec":
            return f"container={self.container}"
        if self.backend == "ssh":
            return f"ssh={self.user}@{self.host}"
        return f"python={self.python}"

    # -- lifecycle ---------------------------------------------------------

    def _launch_command(self) -> list[str]:
        if self.backend == "docker_exec":
            if not self.container:
                raise RosBridgeError("docker_exec ROS 2 bridge requires transport.ros2.container")
            script = _SCRIPT_PATH.read_text()
            cp = subprocess.run(
                [
                    "docker", "exec", "-i", self.container,
                    "sh", "-c",
                    f"mkdir -p {Path(_CONTAINER_SCRIPT).parent} && cat > {_CONTAINER_SCRIPT}",
                ],
                input=script,
                text=True,
                capture_output=True,
                timeout=30,
            )
            if cp.returncode != 0:
                raise RosBridgeError(
                    f"failed to install bridge into container {self.container!r}: {cp.stderr.strip()}"
                )
            env_args: list[str] = []
            for key, value in sorted(self.env.items()):
                env_args.extend(["-e", f"{key}={value}"])
            return [
                "docker", "exec", "-i", *env_args, self.container,
                "bash", "-lc",
                f"source {shlex.quote(self.setup)} >/dev/null 2>&1; exec python3 -u {_CONTAINER_SCRIPT}",
            ]
        if self.backend == "local_subprocess":
            _LOCAL_SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
            _LOCAL_SCRIPT.write_text(_SCRIPT_PATH.read_text())
            exports = "".join(
                f"export {key}={shlex.quote(value)}; " for key, value in sorted(self.env.items())
            )
            return [
                "bash", "-lc",
                f"source {shlex.quote(self.setup)} >/dev/null 2>&1; "
                f"{exports}exec {shlex.quote(self.python)} -u {shlex.quote(str(_LOCAL_SCRIPT))}",
            ]
        if self.backend == "ssh":
            return self._launch_ssh()
        raise RosBridgeError(
            f"unsupported ROS 2 bridge backend {self.backend!r} "
            "(expected 'docker_exec', 'local_subprocess' or 'ssh')"
        )

    def _ssh_base_args(self) -> list[str]:
        if not self.host or not self.user:
            raise RosBridgeError("ssh ROS 2 bridge requires transport.ros2.host and .user")
        args = ["ssh", "-T", "-o", "BatchMode=yes"]
        if self.control_path:
            args += ["-o", f"ControlPath={self.control_path}"]
        if self.identity_file:
            args += ["-i", self.identity_file]
        args += ["-p", str(self.port), f"{self.user}@{self.host}"]
        return args

    def _launch_ssh(self) -> list[str]:
        remote_dir = "~/.cache/robonix_lerobot_bridge"
        remote_script = f"{remote_dir}/ros2_bridge_script.py"
        base = self._ssh_base_args()
        install = subprocess.run(
            [*base, f"mkdir -p {remote_dir} && cat > {remote_script}"],
            input=_SCRIPT_PATH.read_text(),
            text=True,
            capture_output=True,
            timeout=30,
        )
        if install.returncode != 0:
            raise RosBridgeError(
                f"failed to install bridge on {self.user}@{self.host}: {install.stderr.strip()}"
            )
        exports = "".join(
            f"export {key}={shlex.quote(value)}; " for key, value in sorted(self.env.items())
        )
        inner = (
            f"source {shlex.quote(self.setup)} >/dev/null 2>&1; {exports}"
            f"exec {self.python} -u {remote_script}"
        )
        return [*base, f"bash -lc {shlex.quote(inner)}"]

    def start(self, timeout_s: float = 20.0) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        cmd = self._launch_command()
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            # bridge diagnostics go to the parent's stderr
        )
        self._reader = threading.Thread(
            target=self._read_loop, name="ros2-bridge-reader", daemon=True
        )
        self._reader.start()
        if not self._ready.wait(timeout=timeout_s):
            raise RosBridgeError(f"ROS 2 bridge ({self.label}) did not become ready")
        logger.info("ROS 2 bridge ready (%s)", self.label)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                self._send({"op": "close", "id": "_close"})
            except Exception:  # noqa: BLE001
                pass
            try:
                if proc.stdin:
                    proc.stdin.close()
                proc.wait(timeout=3)
            except Exception:  # noqa: BLE001
                proc.kill()
        self._proc = None

    # -- reader ------------------------------------------------------------

    def _read_loop(self) -> None:
        proc = self._proc
        assert proc is not None and proc.stdout is not None
        for raw in proc.stdout:
            raw = raw.strip()
            if not raw:
                continue
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                # rmw_zenoh logs directly to the container's stdout; keep protocol clean.
                logger.debug("ROS 2 bridge stderr-in-stdout: %r", raw[:200])
                continue
            kind = event.get("event")
            if kind == "ready":
                self._ready.set()
            elif kind == "msg":
                sub_id = event["id"]
                with self._cond:
                    seq = self._seq.get(sub_id, 0) + 1
                    self._seq[sub_id] = seq
                    self._latest[sub_id] = (event["data"], seq, time.monotonic())
                    self._cond.notify_all()
            elif kind == "ack":
                key = (event.get("op", ""), event.get("id") or "")
                with self._cond:
                    ev = self._acks.pop(key, None)
                if ev is not None:
                    ev.set()
            elif kind == "error":
                err = event.get("error", "unknown bridge error")
                logger.warning("ROS 2 bridge error: %s", err)
                with self._cond:
                    err_id = str(event.get("id"))
                    self._errors.setdefault(err_id, []).append(err)
                    for key in [k for k in self._acks if k[1] == err_id]:
                        self._acks.pop(key).set()
                    self._cond.notify_all()
        logger.debug("ROS 2 bridge stdout closed (container=%s)", self.container)

    # -- request helpers ---------------------------------------------------

    def _send(self, obj: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.poll() is not None:
            raise RosBridgeError("ROS 2 bridge is not running")
        proc.stdin.write(json.dumps(obj, separators=(",", ":")) + "\n")
        proc.stdin.flush()

    def _request(self, req: dict[str, Any], timeout_s: float = 10.0) -> None:
        key = (req["op"], req["id"])
        ev = threading.Event()
        with self._cond:
            self._acks[key] = ev
        self._send(req)
        got_ack = ev.wait(timeout=timeout_s)
        with self._cond:
            if not got_ack:
                self._acks.pop(key, None)
            errs = self._errors.get(str(req["id"]))
            self._errors.pop(str(req["id"]), None)
        if errs:
            raise RosBridgeError(f"{req['op']} {req['id']} failed: {errs[-1]}")
        if not got_ack:
            raise RosBridgeError(f"{req['op']} {req['id']} timed out after {timeout_s}s")

    # -- public API --------------------------------------------------------

    def subscribe(self, sub_id: str, msg_type: str, topic: str, qos: str = "reliable") -> None:
        self._request({"op": "sub", "id": sub_id, "msg_type": msg_type, "topic": topic, "qos": qos})

    def unsubscribe(self, sub_id: str) -> None:
        if self._proc is None or self._proc.poll() is not None:
            return
        try:
            self._request({"op": "unsub", "id": sub_id}, timeout_s=3.0)
        except RosBridgeError as exc:
            logger.debug("unsubscribe %s: %s", sub_id, exc)
        with self._cond:
            self._latest.pop(sub_id, None)

    def publish(
        self, pub_id: str, msg_type: str, topic: str, data: dict[str, Any], qos: str = "reliable"
    ) -> None:
        self._request({"op": "pub", "id": pub_id, "msg_type": msg_type, "topic": topic, "qos": qos, "data": data})

    def latest(self, sub_id: str) -> tuple[dict[str, Any] | None, int, float | None]:
        """Return (data, seq, age_s) for the most recent message, if any."""
        with self._cond:
            entry = self._latest.get(sub_id)
        if entry is None:
            return None, 0, None
        return entry[0], entry[1], time.monotonic() - entry[2]

    def wait_for_new(self, sub_id: str, after_seq: int = 0, timeout_s: float = 5.0) -> tuple[dict[str, Any], int]:
        """Block until a message with seq > after_seq arrives."""
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while True:
                entry = self._latest.get(sub_id)
                if entry is not None and entry[1] > after_seq:
                    return entry[0], entry[1]
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"no new ROS 2 message on subscription {sub_id!r} within {timeout_s}s")
                self._cond.wait(timeout=min(remaining, 0.2))


def get_bridge(
    *,
    backend: str = "docker_exec",
    container: str = "",
    setup: str = "/opt/ros/humble/setup.bash",
    python: str = "python3",
    env: dict[str, str] | None = None,
    host: str = "",
    user: str = "",
    port: int = 22,
    identity_file: str = "",
    control_path: str = "",
) -> RosBridge:
    env_tuple = tuple(sorted((str(k), str(v)) for k, v in (env or {}).items()))
    key = (backend, container, setup, python, env_tuple, host, user, int(port), identity_file, control_path)
    with _BRIDGES_LOCK:
        bridge = _BRIDGES.get(key)
        if bridge is None or bridge._closed:
            bridge = RosBridge(
                backend=backend, container=container, setup=setup, python=python, env=dict(env_tuple),
                host=host, user=user, port=port, identity_file=identity_file, control_path=control_path,
            )
            bridge.start()
            _BRIDGES[key] = bridge
        return bridge


def close_bridge(
    *,
    backend: str = "docker_exec",
    container: str = "",
    setup: str = "/opt/ros/humble/setup.bash",
    python: str = "python3",
    env: dict[str, str] | None = None,
    host: str = "",
    user: str = "",
    port: int = 22,
    identity_file: str = "",
    control_path: str = "",
) -> None:
    env_tuple = tuple(sorted((str(k), str(v)) for k, v in (env or {}).items()))
    key = (backend, container, setup, python, env_tuple, host, user, int(port), identity_file, control_path)
    with _BRIDGES_LOCK:
        bridge = _BRIDGES.pop(key, None)
    if bridge is not None:
        bridge.close()


def decode_image(data: dict[str, Any]) -> np.ndarray:
    """Decode a bridge `image_jpeg` payload into an RGB uint8 HxWx3 array."""
    import cv2

    raw = base64.b64decode(data["image_b64"])
    bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise RosBridgeError("failed to decode JPEG frame from ROS 2 bridge")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


@atexit.register
def _close_all() -> None:
    with _BRIDGES_LOCK:
        bridges = list(_BRIDGES.values())
        _BRIDGES.clear()
    for b in bridges:
        try:
            b.close()
        except Exception:  # noqa: BLE001
            pass
