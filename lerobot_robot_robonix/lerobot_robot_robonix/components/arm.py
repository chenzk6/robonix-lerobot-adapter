"""Arm component: `robonix/primitive/arm` — joint positions or end-effector pose.

Interface catalog (primitive/arm.md):
  - `arm/joint_states` / `arm/joint_command`  topic_out/in, sensor_msgs/JointState
  - `arm/end_pose` / `arm/pos_command`        topic_out/in, geometry_msgs/Pose
    (Pose carries position xyz + orientation quaternion xyzw, no header/frame;
    the provider documents the shared base frame)

Modes are selected by profile `action_mode`:
  - `joint_position` (default): match joints by NAME from JointState.name,
    unit conversion via ScalarChannel, limits, optional max_relative_target.
  - `end_pose`: expose `<prefix>.x/y/z/qx/qy/qz/qw`; subscribe `arm/end_pose`
    and publish absolute poses to `arm/pos_command`. Optional `pose_limits`
    bound x/y/z; `max_relative_target` bounds per-step position delta.

Execution timing (研 A2): when `control_freq` is set, `max_relative_target`
is interpreted as the allowed change in ONE nominal control step and scaled by
elapsed time via `TimeRateLimiter` (see components/execution.py).
"""

from __future__ import annotations

import math
from typing import Any

from ..transport.base import PublicationHandle, SubscriptionHandle
from .base import Component, ComponentError, ScalarChannel, clip, rate_limit
from .execution import TimeRateLimiter

POSE_POS_AXES = ("x", "y", "z")
POSE_QUAT_AXES = ("qx", "qy", "qz", "qw")


class ArmComponent(Component):
    kind = "arm"

    def __init__(self, spec: Any, transport) -> None:
        super().__init__(spec, transport)
        self._end_pose_mode = spec.action_mode == "end_pose"
        self._channels: list[ScalarChannel] = []
        self._pose_prefix = getattr(spec, "pose_prefix", "ee")
        self._pose_keys: list[str] = (
            [f"{self._pose_prefix}.{a}" for a in POSE_POS_AXES]
            + [f"{self._pose_prefix}.{a}" for a in POSE_QUAT_AXES]
        )
        if not self._end_pose_mode:
            for joint in spec.joints:
                max_rel = joint.max_relative if joint.max_relative is not None else spec.max_relative_target
                self._channels.append(
                    ScalarChannel(
                        lerobot_key=joint.lerobot_key,
                        provider_name=joint.provider_name,
                        provider_index=joint.provider_index,
                        unit=joint.unit,
                        scale=joint.scale,
                        offset=joint.offset,
                        limits=joint.limits,
                        max_relative=max_rel,
                        dimension="angle",
                    )
                )
        self._limiter = TimeRateLimiter(getattr(spec, "control_freq", None))
        self._sub: SubscriptionHandle | None = None
        self._pub: PublicationHandle | None = None
        self._last_state: dict[str, float] | None = None
        self._last_sent: dict[str, float] | None = None

    def capability_requirements(self):
        return self.spec.requirements(self.kind)

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        if self._end_pose_mode:
            return {k: float for k in self._pose_keys}
        return {ch.lerobot_key: float for ch in self._channels}

    @property
    def action_features(self) -> dict[str, type]:
        if self._end_pose_mode:
            return {k: float for k in self._pose_keys}
        return {ch.lerobot_key: float for ch in self._channels}

    # -- lifecycle ---------------------------------------------------------

    def bind(self, consumer_id: str) -> None:
        if self._end_pose_mode:
            self._sub = self.transport.open_subscription(
                consumer_id,
                self.spec.provider,
                self.spec.end_pose_contract,
                self.spec.pose_msg_type,
                self.spec.end_pose_qos,
            )
            try:
                self._pub = self.transport.open_publication(
                    consumer_id,
                    self.spec.provider,
                    self.spec.pos_command_contract,
                    self.spec.pose_msg_type,
                    self.spec.pos_command_qos,
                )
            except Exception:
                self._sub.close()
                self._sub = None
                raise
        else:
            self._sub = self.transport.open_subscription(
                consumer_id,
                self.spec.provider,
                self.spec.state_contract,
                self.spec.state_msg_type,
                self.spec.state_qos,
            )
            try:
                self._pub = self.transport.open_publication(
                    consumer_id,
                    self.spec.provider,
                    self.spec.command_contract,
                    self.spec.command_msg_type,
                    self.spec.command_qos,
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
        self._last_state = None
        self._last_sent = None
        self._limiter.reset()

    # -- shared state fetch ------------------------------------------------

    def _latest_message(self) -> dict[str, Any]:
        assert self._sub is not None, f"{self.kind}: component is not bound"
        data, _seq, age = self._sub.latest()
        if data is None:
            data, _seq = self._sub.wait_for_new(after_seq=0, timeout_s=3.0)
            age = 0.0
        elif age is not None and age > self.spec.state_stale_s:
            raise TimeoutError(f"{self.kind}: state is stale ({age:.2f}s old)")
        return data["msg"]

    # -- joint_position mode ----------------------------------------------

    def _provider_index(self, channel: ScalarChannel, profile_index: int, names: list[str], positions: list[Any]) -> int:
        if channel.provider_name and channel.provider_name in names:
            return names.index(channel.provider_name)
        if names:
            raise ComponentError(
                f"{self.kind}: provider joint_states does not contain joint "
                f"'{channel.provider_name}' (provider names: {names})"
            )
        idx = channel.provider_index if channel.provider_index is not None else profile_index
        if idx < 0 or idx >= len(positions):
            raise ComponentError(
                f"{self.kind}: joint '{channel.provider_name}' expects index {idx} "
                f"but joint_states has {len(positions)} position(s) and no names"
            )
        return idx

    def _read_joint_state(self) -> dict[str, float]:
        msg = self._latest_message()
        names = [str(n) for n in (msg.get("name") or [])]
        positions = msg.get("position") or []
        if not positions:
            raise ComponentError(f"{self.kind}: joint_states message has no position field (supported: position)")
        out: dict[str, float] = {}
        for i, ch in enumerate(self._channels):
            idx = self._provider_index(ch, i, names, positions)
            out[ch.lerobot_key] = ch.to_canonical(float(positions[idx]))
        self._last_state = out
        return dict(out)

    def _publish_order(self, targets: dict[str, float]) -> tuple[list[str], list[float]]:
        """Names/positions to publish. Uses provider_index ordering when every
        joint declares one (providers that ignore JointState.name)."""
        if all(ch.provider_index is not None for ch in self._channels):
            ordered = sorted(self._channels, key=lambda ch: ch.provider_index)  # type: ignore[arg-type]
        else:
            ordered = self._channels
        names = [ch.provider_name for ch in ordered]
        positions = [ch.from_canonical(targets[ch.lerobot_key]) for ch in ordered]
        return names, positions

    def _command_joint(self, action: dict[str, float]) -> dict[str, float]:
        assert self._pub is not None, f"{self.kind}: component is not bound"
        missing = [ch.lerobot_key for ch in self._channels if ch.lerobot_key not in action]
        if missing:
            raise KeyError(f"{self.kind}: action is missing keys {missing}")

        # One timing scale per command (not per joint).
        needs_scale = any(ch.max_relative is not None for ch in self._channels)
        scale = self._limiter.step_scale() if needs_scale else 1.0

        targets: dict[str, float] = {}
        for ch in self._channels:
            value = ch.clamp(float(action[ch.lerobot_key]))
            if ch.max_relative is not None:
                ref = None
                if self._last_state is not None:
                    ref = self._last_state.get(ch.lerobot_key)
                if ref is None and self._last_sent is not None:
                    ref = self._last_sent.get(ch.lerobot_key)
                if ref is None:
                    try:
                        ref = self.read_state()[ch.lerobot_key]
                    except Exception as exc:  # noqa: BLE001
                        raise ComponentError(
                            f"{self.kind}: cannot rate-limit '{ch.lerobot_key}' without a current joint state: {exc}"
                        ) from exc
                value = rate_limit(value, ref, ch.max_relative * scale)
            targets[ch.lerobot_key] = value

        names, positions = self._publish_order(targets)
        self._pub.publish({"name": names, "position": positions})
        self._last_sent = dict(targets)
        return dict(targets)

    # -- end_pose mode -----------------------------------------------------

    def _read_pose_state(self) -> dict[str, float]:
        msg = self._latest_message()
        pos = msg.get("position") or {}
        ori = msg.get("orientation") or {}
        vals = {
            f"{self._pose_prefix}.x": float(pos.get("x", 0.0)),
            f"{self._pose_prefix}.y": float(pos.get("y", 0.0)),
            f"{self._pose_prefix}.z": float(pos.get("z", 0.0)),
            f"{self._pose_prefix}.qx": float(ori.get("x", 0.0)),
            f"{self._pose_prefix}.qy": float(ori.get("y", 0.0)),
            f"{self._pose_prefix}.qz": float(ori.get("z", 0.0)),
            f"{self._pose_prefix}.qw": float(ori.get("w", 1.0)),
        }
        self._last_state = vals
        return dict(vals)

    def _pose_limits_for(self, axis: str) -> tuple[float, float] | None:
        limits = getattr(self.spec, "pose_limits", None)
        if not limits:
            return None
        return limits.get(axis)

    def _publish_pose(self, vals: dict[str, float]) -> None:
        assert self._pub is not None
        p = self._pose_prefix
        self._pub.publish(
            {
                "position": {"x": vals[f"{p}.x"], "y": vals[f"{p}.y"], "z": vals[f"{p}.z"]},
                "orientation": {
                    "x": vals[f"{p}.qx"],
                    "y": vals[f"{p}.qy"],
                    "z": vals[f"{p}.qz"],
                    "w": vals[f"{p}.qw"],
                },
            }
        )

    def _command_pose(self, action: dict[str, float]) -> dict[str, float]:
        assert self._pub is not None, f"{self.kind}: component is not bound"
        missing = [k for k in self._pose_keys if k not in action]
        if missing:
            raise KeyError(f"{self.kind}: action is missing keys {missing}")

        p = self._pose_prefix
        raw = {k: float(action[k]) for k in self._pose_keys}
        for k, v in raw.items():
            if not math.isfinite(v):
                raise ComponentError(f"{self.kind}: action '{k}' is not finite ({v})")

        # Position: workspace limits + optional time-scaled max_relative_target.
        max_rel = getattr(self.spec, "max_relative_target", None)
        scale = self._limiter.step_scale() if max_rel is not None else 1.0
        positions: dict[str, float] = {}
        for axis in POSE_POS_AXES:
            key = f"{p}.{axis}"
            value = raw[key]
            lim = self._pose_limits_for(axis)
            if lim is not None:
                value = clip(value, lim)
            if max_rel is not None:
                ref = None
                if self._last_state is not None:
                    ref = self._last_state.get(key)
                if ref is None and self._last_sent is not None:
                    ref = self._last_sent.get(key)
                if ref is None:
                    try:
                        ref = self.read_state()[key]
                    except Exception as exc:  # noqa: BLE001
                        raise ComponentError(
                            f"{self.kind}: cannot rate-limit '{key}' without a current pose: {exc}"
                        ) from exc
                value = rate_limit(value, ref, max_rel * scale)
            positions[axis] = value

        # Orientation: keep direction, normalize to a unit quaternion.
        q = [raw[f"{p}.qx"], raw[f"{p}.qy"], raw[f"{p}.qz"], raw[f"{p}.qw"]]
        norm = math.sqrt(sum(c * c for c in q))
        if norm < 1e-6:
            raise ComponentError(f"{self.kind}: action quaternion has zero norm")
        q = [c / norm for c in q]

        sent = {
            f"{p}.x": positions["x"],
            f"{p}.y": positions["y"],
            f"{p}.z": positions["z"],
            f"{p}.qx": q[0],
            f"{p}.qy": q[1],
            f"{p}.qz": q[2],
            f"{p}.qw": q[3],
        }
        self._publish_pose(sent)
        self._last_sent = dict(sent)
        return dict(sent)

    # -- Component API -----------------------------------------------------

    def read_state(self) -> dict[str, float]:
        return self._read_pose_state() if self._end_pose_mode else self._read_joint_state()

    def command(self, action: dict[str, float]) -> dict[str, float]:
        return self._command_pose(action) if self._end_pose_mode else self._command_joint(action)

    def stop(self) -> None:
        """Hold the last measured pose/joint positions (best effort, still clamped)."""
        if self._pub is None or self._last_state is None:
            return
        try:
            if self._end_pose_mode:
                hold = dict(self._last_state)
                p = self._pose_prefix
                for axis in POSE_POS_AXES:
                    key = f"{p}.{axis}"
                    lim = self._pose_limits_for(axis)
                    hold[key] = clip(hold[key], lim) if lim is not None else hold[key]
                self._publish_pose(hold)
            else:
                hold = dict(self._last_state)
                for ch in self._channels:
                    hold[ch.lerobot_key] = ch.clamp(hold[ch.lerobot_key])
                names, positions = self._publish_order(hold)
                self._pub.publish({"name": names, "position": positions})
        except Exception:  # noqa: BLE001
            pass
