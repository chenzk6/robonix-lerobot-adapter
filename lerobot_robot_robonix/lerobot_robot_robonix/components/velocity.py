"""Shared implementation for velocity-controlled bases (chassis + quadruped).

Both `robonix/primitive/chassis` and `robonix/primitive/quadruped` expose the
same motion data plane in the interface catalog:
  - `odom`      topic_out, nav_msgs/Odometry
  - `twist_in`  topic_in,  geometry_msgs/Twist
Only the contract IDs / provider name differ, and those come from the profile.
"""

from __future__ import annotations

import math
from typing import Any

from ..transport.base import PublicationHandle, SubscriptionHandle
from .base import Component, ComponentError, clip


def _yaw_from_quaternion(q: dict[str, Any]) -> float:
    x = float(q.get("x", 0.0))
    y = float(q.get("y", 0.0))
    z = float(q.get("z", 0.0))
    w = float(q.get("w", 1.0))
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class BaseVelocityComponent(Component):
    """odom -> observation.state fields; x.vel/y.vel/theta.vel -> twist_in.

    Keys follow LeRobot's LeKiwi base naming: `x.vel`, `y.vel`, `theta.vel`
    (plus `x.pos`, `y.pos`, `theta.pos` for odometry pose).
    """

    kind = "velocity_base"
    OBS_KEYS = ("x.pos", "y.pos", "theta.pos", "x.vel", "y.vel", "theta.vel")
    ACTION_KEYS = ("x.vel", "y.vel", "theta.vel")

    def __init__(self, spec: Any, transport) -> None:
        super().__init__(spec, transport)
        self._sub: SubscriptionHandle | None = None
        self._pub: PublicationHandle | None = None
        self._consumer_id: str | None = None

    def capability_requirements(self):
        return self.spec.requirements(self.kind)

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        return {key: float for key in self.OBS_KEYS}

    @property
    def action_features(self) -> dict[str, type]:
        return {key: float for key in self.ACTION_KEYS}

    # -- lifecycle ---------------------------------------------------------

    def bind(self, consumer_id: str) -> None:
        self._consumer_id = consumer_id
        self._sub = self.transport.open_subscription(
            consumer_id,
            self.spec.provider,
            self.spec.odom_contract,
            self.spec.odom_msg_type,
            self.spec.odom_qos,
        )
        try:
            self._pub = self.transport.open_publication(
                consumer_id,
                self.spec.provider,
                self.spec.twist_in_contract,
                self.spec.twist_msg_type,
                self.spec.twist_qos,
            )
        except Exception:
            self._sub.close()
            self._sub = None
            raise
        self._bound = True

    def close(self) -> None:
        if self._sub is not None:
            self._sub.close()
            self._sub = None
        if self._pub is not None:
            self._pub.close()
            self._pub = None
        self._bound = False

    # -- observation / action ---------------------------------------------

    def read_state(self) -> dict[str, float]:
        if self._sub is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        data, _seq, age = self._sub.latest()
        if data is None:
            data, _seq = self._sub.wait_for_new(after_seq=0, timeout_s=3.0)
            age = 0.0
        elif age is not None and age > self.spec.state_stale_s:
            raise TimeoutError(f"{self.kind}: odometry is stale ({age:.2f}s old)")
        msg = data["msg"]
        pose = msg["pose"]["pose"]
        twist = msg["twist"]["twist"]
        return {
            "x.pos": float(pose["position"]["x"]),
            "y.pos": float(pose["position"]["y"]),
            "theta.pos": _yaw_from_quaternion(pose["orientation"]),
            "x.vel": float(twist["linear"]["x"]),
            "y.vel": float(twist["linear"]["y"]),
            "theta.vel": float(twist["angular"]["z"]),
        }

    def command(self, action: dict[str, float]) -> dict[str, float]:
        if self._pub is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        missing = [k for k in self.ACTION_KEYS if k not in action]
        if missing:
            raise KeyError(f"{self.kind}: action is missing keys {missing}")
        vx = clip(float(action["x.vel"]), (-self.spec.max_linear_vel, self.spec.max_linear_vel))
        vy = clip(float(action["y.vel"]), (-self.spec.max_linear_y_vel, self.spec.max_linear_y_vel))
        wz = clip(float(action["theta.vel"]), (-self.spec.max_angular_vel, self.spec.max_angular_vel))
        self._pub.publish(
            {
                "linear": {"x": vx, "y": vy, "z": 0.0},
                "angular": {"x": 0.0, "y": 0.0, "z": wz},
            }
        )
        return {"x.vel": vx, "y.vel": vy, "theta.vel": wz}

    def stop(self) -> None:
        if self._pub is None:
            return
        try:
            self.command({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        except Exception:  # noqa: BLE001
            pass

    # -- one-shot RPC motion commands (not LeRobot action dimensions) -----

    def move(
        self,
        *,
        linear_x: float = 0.0,
        linear_y: float = 0.0,
        linear_z: float = 0.0,
        angular_x: float = 0.0,
        angular_y: float = 0.0,
        angular_z: float = 0.0,
        duration_sec: float = 0.0,
        forward_m: float = 0.0,
        rotate_deg: float = 0.0,
    ) -> dict[str, Any]:
        """Invoke the optional `<kind>/move` rpc (one bounded motion, then stop).

        Per the interface catalog this is a discrete open-loop command; for
        continuous velocity control use `command()`/twist_in, and for
        obstacle-aware navigation use `robonix/service/navigation/navigate`.
        """
        contract = getattr(self.spec, "move_contract", "")
        if not contract:
            raise ComponentError(f"{self.kind}: no move_contract configured in profile")
        if self._consumer_id is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        if not getattr(self.transport, "supports_rpc", False):
            raise ComponentError(
                f"{self.kind}: contract '{contract}' needs an rpc-capable transport backend "
                f"(current backend {self.transport.name!r})"
            )
        payload = {
            "command": {
                "linear_x": float(linear_x),
                "linear_y": float(linear_y),
                "linear_z": float(linear_z),
                "angular_x": float(angular_x),
                "angular_y": float(angular_y),
                "angular_z": float(angular_z),
                "duration_sec": float(duration_sec),
                "forward_m": float(forward_m),
                "rotate_deg": float(rotate_deg),
            }
        }
        return self.transport.rpc(self._consumer_id, self.spec.provider, contract, payload)


    # -- posture rpc (optional, profile-configured contracts) --------------

    def set_posture(self, posture_name: str) -> dict[str, Any]:
        """Invoke the optional posture rpc (e.g. standard `quadruped/posture`
        or the Lite3 provider's `robonix/primitive/chassis/posture`)."""
        contract = getattr(self.spec, "posture_contract", None)
        if not contract:
            raise ComponentError(f"{self.kind}: no posture_contract configured in profile")
        if self._consumer_id is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        if not getattr(self.transport, "supports_rpc", False):
            raise ComponentError(
                f"{self.kind}: contract '{contract}' needs an rpc-capable transport backend "
                f"(current backend {self.transport.name!r})"
            )
        resp = self.transport.rpc(
            self._consumer_id, self.spec.provider, contract, {"posture_name": str(posture_name)}
        )
        if "success" in resp and not resp["success"]:
            raise ComponentError(
                f"{self.kind}: posture '{posture_name}' rejected: {resp.get('message', '')}"
            )
        return resp

    def get_posture(self) -> dict[str, Any]:
        """Invoke the optional posture-read rpc (e.g. Lite3 `chassis/get_posture`)."""
        contract = getattr(self.spec, "get_posture_contract", None)
        if not contract:
            raise ComponentError(f"{self.kind}: no get_posture_contract configured in profile")
        if self._consumer_id is None:
            raise ComponentError(f"{self.kind}: component is not bound")
        if not getattr(self.transport, "supports_rpc", False):
            raise ComponentError(
                f"{self.kind}: contract '{contract}' needs an rpc-capable transport backend "
                f"(current backend {self.transport.name!r})"
            )
        return self.transport.rpc(self._consumer_id, self.spec.provider, contract, {})
