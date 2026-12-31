"""IMU component: `robonix/primitive/imu/imu` (topic_out, sensor_msgs/Imu).

Observation-only. Keys default to the `imu` prefix:
  imu.acc.x/y/z, imu.gyro.x/y/z, imu.quat.x/y/z/w
Canonical units: acceleration m/s^2, angular velocity rad/s (sensor_msgs/Imu).
"""

from __future__ import annotations

from typing import Any

from ..transport.base import SubscriptionHandle
from .base import Component, ComponentError


class ImuComponent(Component):
    kind = "imu"

    def __init__(self, spec: Any, transport) -> None:
        super().__init__(spec, transport)
        self._sub: SubscriptionHandle | None = None
        self._keys = spec.observation_keys()

    def capability_requirements(self):
        return self.spec.requirements(self.kind)

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {key: float for key in self._keys}

    @property
    def action_features(self) -> dict[str, type]:
        return {}

    def bind(self, consumer_id: str) -> None:
        self._sub = self.transport.open_subscription(
            consumer_id,
            self.spec.provider,
            self.spec.contract,
            self.spec.msg_type,
            self.spec.qos,
        )
        self._bound = True

    def close(self) -> None:
        if self._sub is not None:
            self._sub.close()
            self._sub = None
        self._bound = False

    def read_state(self) -> dict[str, float]:
        if self._sub is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        data, _seq, age = self._sub.latest()
        if data is None:
            data, _seq = self._sub.wait_for_new(after_seq=0, timeout_s=3.0)
            age = 0.0
        elif age is not None and age > self.spec.state_stale_s:
            raise TimeoutError(f"{self.kind}: imu is stale ({age:.2f}s old)")
        msg = data["msg"]
        acc = msg.get("linear_acceleration") or {}
        gyro = msg.get("angular_velocity") or {}
        quat = msg.get("orientation") or {}
        p = self.spec.prefix
        return {
            f"{p}.acc.x": float(acc.get("x", 0.0)),
            f"{p}.acc.y": float(acc.get("y", 0.0)),
            f"{p}.acc.z": float(acc.get("z", 0.0)),
            f"{p}.gyro.x": float(gyro.get("x", 0.0)),
            f"{p}.gyro.y": float(gyro.get("y", 0.0)),
            f"{p}.gyro.z": float(gyro.get("z", 0.0)),
            f"{p}.quat.x": float(quat.get("x", 0.0)),
            f"{p}.quat.y": float(quat.get("y", 0.0)),
            f"{p}.quat.z": float(quat.get("z", 0.0)),
            f"{p}.quat.w": float(quat.get("w", 1.0)),
        }
