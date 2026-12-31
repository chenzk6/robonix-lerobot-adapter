"""Camera component: `robonix/primitive/camera` (rgb/depth + calibration metadata).

Interface catalog (primitive/camera.md):
  - `camera/rgb`   topic_out, sensor_msgs/Image            -> observation `<name>`
  - `camera/depth` topic_out, sensor_msgs/Image            -> observation `<name>_depth`
  - `camera/intrinsics` topic_out, sensor_msgs/CameraInfo  -> `camera.intrinsics` metadata
  - `camera/extrinsics` topic_out, TransformStamped        -> `camera.extrinsics` metadata
  - `camera/snapshot` rpc (gRPC/MCP)                       -> `camera.snapshot()` helper

The component uses only `TransportBackend` handles (subscriptions + rpc for
snapshot). Depth is transported losslessly (`depth_raw` payload) because JPEG
would corrupt metric values. Intrinsics/extrinsics are calibration metadata,
not per-frame LeRobot observations; they are read once at bind time through
their (latched) topics and exposed as component properties for transforms/logs.
"""

from __future__ import annotations

import base64
import logging
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..transport.base import SubscriptionHandle
from .base import Component, ComponentError

logger = logging.getLogger(__name__)

__all__ = ["CameraComponent"]


def _decode_frame(data: dict[str, Any]) -> NDArray[Any]:
    """Decode an RGB transport payload into an RGB uint8 HxWx3 array."""
    kind = data.get("kind")
    if kind == "image":
        frame = data.get("frame")
        if not isinstance(frame, np.ndarray):
            raise ComponentError(f"camera payload kind='image' has no ndarray frame: {type(frame)}")
        return frame
    if kind == "image_jpeg":
        import cv2

        raw = base64.b64decode(data["image_b64"])
        bgr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ComponentError("camera: failed to decode JPEG frame")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    raise ComponentError(f"camera: unsupported frame payload kind {kind!r}")


def _array_from_raw(raw: bytes, encoding: str, width: int, height: int) -> NDArray[Any]:
    enc = (encoding or "").lower()
    if enc == "32fc1":
        arr = np.frombuffer(raw, dtype="<f4").reshape(height, width).astype(np.float32, copy=False)
        return arr[..., None]
    if enc in ("16uc1", "mono16"):
        arr = np.frombuffer(raw, dtype="<u2").reshape(height, width)
        return arr[..., None]
    if enc in ("rgb8", "bgr8", "rgba8", "bgra8"):
        ch = 4 if enc.endswith("a8") else 3
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(height, width, ch)
        if enc == "rgb8":
            return arr.copy()
        if enc == "bgr8":
            return arr[:, :, ::-1].copy()
        if enc == "rgba8":
            return arr[:, :, :3].copy()
        return arr[:, :, 2::-1].copy()  # bgra8 -> rgb
    if enc in ("mono8", "8uc1"):
        return np.frombuffer(raw, dtype=np.uint8).reshape(height, width, 1).copy()
    raise ComponentError(f"camera: unsupported raw image encoding {encoding!r}")


def _decode_depth(data: dict[str, Any]) -> NDArray[Any]:
    """Decode a lossless depth payload into HxWx1 (float32 meters or uint16 mm)."""
    kind = data.get("kind")
    if kind == "depth_raw":
        raw = base64.b64decode(data["data_b64"])
        return _array_from_raw(raw, data.get("encoding", "32FC1"), int(data["width"]), int(data["height"]))
    if kind == "depth":
        frame = data.get("frame")
        if isinstance(frame, np.ndarray):
            return frame
    raise ComponentError(f"camera: unsupported depth payload kind {kind!r}")


class CameraComponent(Component):
    kind = "camera"

    def __init__(self, spec: Any, transport, name: str | None = None) -> None:
        super().__init__(spec, transport)
        self.name = name or spec.name
        self._sub: SubscriptionHandle | None = None
        self._depth_sub: SubscriptionHandle | None = None
        self._consumer_id: str | None = None
        self._cached_frame: NDArray[Any] | None = None
        self._cached_seq: int = 0
        self._cached_depth: NDArray[Any] | None = None
        self._cached_depth_seq: int = 0
        # Calibration metadata read once at bind time (None when not configured)
        self.intrinsics: dict[str, Any] | None = None
        self.extrinsics: dict[str, Any] | None = None

    def capability_requirements(self):
        return self.spec.requirements()

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        features: dict[str, type | tuple] = {self.name: (self.spec.height, self.spec.width, 3)}
        if getattr(self.spec, "depth_contract", None):
            features[f"{self.name}_depth"] = (self.spec.height, self.spec.width, 1)
        return features

    @property
    def action_features(self) -> dict[str, type]:
        return {}

    # -- lifecycle ---------------------------------------------------------

    def _read_metadata(self, contract: str, qos: str, label: str, timeout_s: float = 10.0) -> dict[str, Any]:
        assert self._consumer_id is not None
        handle = self.transport.open_subscription(
            self._consumer_id,
            self.spec.provider,
            contract,
            "sensor_msgs/CameraInfo" if label == "intrinsics" else
            ("geometry_msgs/TransformStamped" if label == "extrinsics" else "sensor_msgs/Image"),
            qos,
        )
        try:
            data, _seq, _age = handle.latest()
            if data is None:
                data, _seq = handle.wait_for_new(after_seq=0, timeout_s=timeout_s)
            msg = data.get("msg", data)
            if not isinstance(msg, dict):
                raise ComponentError(f"camera '{self.name}': {label} metadata is not a message")
            return msg
        finally:
            handle.close()

    def bind(self, consumer_id: str) -> None:
        self._consumer_id = consumer_id
        self._sub = self.transport.open_subscription(
            consumer_id,
            self.spec.provider,
            self.spec.contract,
            self.spec.msg_type,
            self.spec.qos,
        )
        try:
            # Warmup: wait for a first frame so connect() fails clearly.
            self._read_frame(wait_timeout_s=15.0, check_age=False)
            if getattr(self.spec, "depth_contract", None):
                self._depth_sub = self.transport.open_subscription(
                    consumer_id,
                    self.spec.provider,
                    self.spec.depth_contract,
                    self.spec.msg_type,
                    self.spec.depth_qos,
                )
                self._read_depth(wait_timeout_s=15.0)
            if getattr(self.spec, "intrinsics_contract", None):
                self.intrinsics = self._read_metadata(
                    self.spec.intrinsics_contract, self.spec.intrinsics_qos, "intrinsics"
                )
            if getattr(self.spec, "extrinsics_contract", None):
                self.extrinsics = self._read_metadata(
                    self.spec.extrinsics_contract, self.spec.extrinsics_qos, "extrinsics"
                )
        except Exception:
            self.close()
            raise
        self._bound = True
        logger.info(
            "camera '%s' bound: provider=%s contract=%s depth=%s intrinsics=%s extrinsics=%s",
            self.name,
            self.spec.provider,
            self.spec.contract,
            bool(getattr(self.spec, "depth_contract", None)),
            self.intrinsics is not None,
            self.extrinsics is not None,
        )

    def close(self) -> None:
        for attr in ("_sub", "_depth_sub"):
            handle = getattr(self, attr)
            if handle is not None:
                handle.close()
                setattr(self, attr, None)
        self._bound = False
        self._cached_frame = None
        self._cached_seq = 0
        self._cached_depth = None
        self._cached_depth_seq = 0

    # -- observation -------------------------------------------------------

    def _read_frame(self, wait_timeout_s: float, check_age: bool = True) -> NDArray[Any]:
        if self._sub is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        data, seq, age = self._sub.latest()
        if data is None or seq == 0:
            data, seq = self._sub.wait_for_new(after_seq=0, timeout_s=wait_timeout_s)
            age = 0.0
        if check_age and age is not None and age * 1000.0 > self.spec.max_frame_age_ms:
            raise TimeoutError(
                f"camera '{self.name}': latest frame is {age * 1000.0:.0f}ms old "
                f"(> {self.spec.max_frame_age_ms}ms)"
            )
        if seq != self._cached_seq or self._cached_frame is None:
            self._cached_frame = _decode_frame(data)
            self._cached_seq = seq
            if self._cached_frame.shape[:2] != (self.spec.height, self.spec.width):
                raise ComponentError(
                    f"camera '{self.name}': frame shape {self._cached_frame.shape[:2]} does not match "
                    f"profile width/height ({self.spec.height}, {self.spec.width})"
                )
        return self._cached_frame

    def _read_depth(self, wait_timeout_s: float) -> NDArray[Any]:
        if self._depth_sub is None:
            raise ComponentError(f"{self.kind}: depth subscription is not bound")
        data, seq, _age = self._depth_sub.latest()
        if data is None or seq == 0:
            data, seq = self._depth_sub.wait_for_new(after_seq=0, timeout_s=wait_timeout_s)
        if seq != self._cached_depth_seq or self._cached_depth is None:
            depth = _decode_depth(data)
            if depth.shape[:2] != (self.spec.height, self.spec.width):
                raise ComponentError(
                    f"camera '{self.name}': depth shape {depth.shape[:2]} does not match "
                    f"profile width/height ({self.spec.height}, {self.spec.width})"
                )
            self._cached_depth = depth
            self._cached_depth_seq = seq
        return self._cached_depth

    def read_state(self) -> dict[str, Any]:
        """Return `{<name>: RGB frame [, <name>_depth: depth frame]}`."""
        obs: dict[str, Any] = {self.name: self._read_frame(wait_timeout_s=3.0, check_age=True)}
        if self._depth_sub is not None:
            obs[f"{self.name}_depth"] = self._read_depth(wait_timeout_s=3.0)
        return obs

    def read(self) -> NDArray[Any]:
        return self._read_frame(wait_timeout_s=5.0, check_age=False)

    def read_latest(self, max_age_ms: int | None = None) -> NDArray[Any]:
        assert self._sub is not None
        data, seq, age = self._sub.latest()
        if data is None or seq == 0:
            data, seq = self._sub.wait_for_new(after_seq=0, timeout_s=3.0)
            age = 0.0
        limit = self.spec.max_frame_age_ms if max_age_ms is None else max_age_ms
        if age is not None and age * 1000.0 > limit:
            raise TimeoutError(f"camera '{self.name}': latest frame is {age * 1000.0:.0f}ms old (> {limit}ms)")
        if seq != self._cached_seq or self._cached_frame is None:
            self._cached_frame = _decode_frame(data)
            self._cached_seq = seq
        return self._cached_frame

    # -- snapshot rpc ------------------------------------------------------

    def _decode_snapshot_image(self, image: dict[str, Any], label: str) -> NDArray[Any]:
        if not image:
            raise ComponentError(f"camera '{self.name}': {label} response has no image field")
        raw = image.get("data", b"")
        if isinstance(raw, str):
            try:
                raw = base64.b64decode(raw)
            except Exception:  # noqa: BLE001
                raw = raw.encode("latin-1")
        raw = bytes(raw)
        width = int(image.get("width", 0))
        height = int(image.get("height", 0))
        encoding = str(image.get("encoding", "rgb8"))
        # JPEG snapshots (common for MCP tools: encoding="jpeg", 8-bit visualization)
        if encoding.lower() in ("jpeg", "jpg") or raw[:2] == b"\xff\xd8":
            import cv2

            arr = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if arr is None:
                raise ComponentError(f"camera '{self.name}': failed to decode {label} JPEG")
            if arr.ndim == 2:
                return arr[..., None]
            if arr.shape[2] == 3:
                return cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
            if arr.shape[2] == 4:
                return cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB)
            return arr
        if width <= 0 or height <= 0:
            raise ComponentError(f"camera '{self.name}': {label} image has invalid dimensions {width}x{height}")
        return _array_from_raw(raw, encoding, width, height)

    def _snapshot_rpc(self, contract: str, label: str) -> NDArray[Any]:
        if self._consumer_id is None:
            raise ComponentError(f"camera '{self.name}': component is not bound")
        if not getattr(self.transport, "supports_rpc", False):
            raise ComponentError(
                f"camera '{self.name}': contract '{contract}' needs an rpc-capable transport backend"
            )
        resp = self.transport.rpc(self._consumer_id, self.spec.provider, contract, {})
        payload = resp
        if "image" not in payload and isinstance(payload.get("result"), dict):
            payload = payload["result"]
        return self._decode_snapshot_image(payload.get("image") or {}, label)

    def snapshot(self) -> NDArray[Any]:
        """Fetch one frame via the optional `camera/snapshot` rpc (gRPC or MCP)."""
        contract = getattr(self.spec, "snapshot_contract", None)
        if not contract:
            raise ComponentError(f"camera '{self.name}': snapshot_contract not configured in profile")
        return self._snapshot_rpc(contract, "snapshot")

    def depth_snapshot(self) -> NDArray[Any]:
        """Fetch one depth frame via the optional `camera/depth_snapshot` rpc
        (gRPC or MCP). MCP providers often return an 8-bit JPEG visualization
        (grayscale HxWx1) rather than metric depth."""
        contract = getattr(self.spec, "depth_snapshot_contract", None)
        if not contract:
            raise ComponentError(
                f"camera '{self.name}': depth_snapshot_contract not configured in profile"
            )
        return self._snapshot_rpc(contract, "depth_snapshot")
