"""Gripper component: `robonix/primitive/gripper`.

Interface catalog (primitive/gripper.md):
  - `gripper/state` (topic_out, gripper/GripperState) -> observation: opening width
  - `gripper/move`  (rpc)                            -> absolute opening width command
  - `gripper/open` / `gripper/stop` (rpc, optional)  -> used by stop()
  - `gripper/info`  (rpc, optional)                  -> static metadata (not queried yet)

Notes
  - Commands are RPC contracts; the profile's transport backend must support
    RPC (`TransportBackend.supports_rpc`), otherwise bind() fails explicitly.
  - The catalog forbids silently clamping unreachable widths; this component
    only clamps the normalized LeRobot action to its declared [0, 1] domain
    (or >= 0 m when no range is configured) and forwards the rest verbatim,
    relying on the provider's `ok=false` rejection.
"""

from __future__ import annotations

from typing import Any

from ..transport.base import SubscriptionHandle
from .base import Component, ComponentError, clip


class GripperComponent(Component):
    kind = "gripper"

    def __init__(self, spec: Any, transport) -> None:
        super().__init__(spec, transport)
        self._sub: SubscriptionHandle | None = None
        self._consumer_id: str | None = None
        self._last_state: float | None = None

    def capability_requirements(self):
        return self.spec.requirements(self.kind)

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {self.spec.lerobot_key: float}

    @property
    def action_features(self) -> dict[str, type]:
        return {self.spec.lerobot_key: float}

    # -- lifecycle ---------------------------------------------------------

    def bind(self, consumer_id: str) -> None:
        if not self.transport.supports_rpc:
            raise ComponentError(
                f"{self.kind}: provider '{self.spec.provider}' needs rpc contract "
                f"'{self.spec.command_contract}', but transport backend {self.transport.name!r} "
                f"supports only {list(self.transport.supported_transports)}"
            )
        self._consumer_id = consumer_id
        self._sub = self.transport.open_subscription(
            consumer_id,
            self.spec.provider,
            self.spec.state_contract,
            self.spec.state_msg_type,
            self.spec.state_qos,
        )
        self._bound = True

    def close(self) -> None:
        if self._sub is not None:
            self._sub.close()
            self._sub = None
        self._bound = False
        self._last_state = None

    # -- value mapping -----------------------------------------------------

    def _normalize(self, width_m: float) -> float:
        if self.spec.range is None:
            return width_m
        lo, hi = self.spec.range
        return (width_m - lo) / (hi - lo)

    def _denormalize(self, value: float) -> float:
        if self.spec.range is None:
            return value
        lo, hi = self.spec.range
        return lo + value * (hi - lo)

    # -- observation / action ---------------------------------------------

    def read_state(self) -> dict[str, float]:
        if self._sub is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        data, _seq, age = self._sub.latest()
        if data is None:
            data, _seq = self._sub.wait_for_new(after_seq=0, timeout_s=3.0)
            age = 0.0
        elif age is not None and age > self.spec.state_stale_s:
            raise TimeoutError(f"{self.kind}: gripper state is stale ({age:.2f}s old)")
        msg = data["msg"]
        if not msg.get("opening_width_valid", False):
            raise ComponentError(f"{self.kind}: gripper state reports opening_width_valid=false")
        value = self._normalize(float(msg["opening_width_m"]))
        self._last_state = value
        return {self.spec.lerobot_key: value}

    def command(self, action: dict[str, float]) -> dict[str, float]:
        if self._consumer_id is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        if self.spec.lerobot_key not in action:
            raise KeyError(f"{self.kind}: action is missing key '{self.spec.lerobot_key}'")
        target = float(action[self.spec.lerobot_key])
        if self.spec.range is not None:
            target = clip(target, (0.0, 1.0))
        else:
            target = max(0.0, target)
        width_m = self._denormalize(target)
        resp = self.transport.rpc(
            self._consumer_id,
            self.spec.provider,
            self.spec.command_contract,
            {"opening_width_m": width_m, "relative_speed": 0.0},
        )
        if not bool(resp.get("ok", True)):
            raise ComponentError(f"{self.kind}: move rejected by provider: {resp.get('message', '')}")
        return {self.spec.lerobot_key: target}

    def stop(self) -> None:
        if self._consumer_id is None:
            return
        try:
            self.transport.rpc(
                self._consumer_id, self.spec.provider, self.spec.stop_contract, {}
            )
        except Exception:  # noqa: BLE001
            pass

    def open(self) -> dict[str, Any]:
        """Invoke `gripper/open` rpc (drive to max opening width)."""
        if self._consumer_id is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        resp = self.transport.rpc(
            self._consumer_id, self.spec.provider, self.spec.open_contract, {"relative_speed": 0.0}
        )
        if not bool(resp.get("ok", True)):
            raise ComponentError(f"{self.kind}: open rejected by provider: {resp.get('message', '')}")
        return resp

    def info(self) -> dict[str, Any]:
        """Query static gripper metadata via `gripper/info` rpc."""
        if self._consumer_id is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        return self.transport.rpc(self._consumer_id, self.spec.provider, self.spec.info_contract, {})
