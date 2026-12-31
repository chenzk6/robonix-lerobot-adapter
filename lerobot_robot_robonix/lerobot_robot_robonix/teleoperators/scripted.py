"""Deterministic scripted teleoperator for pipeline tests (no input device).

Emits per-key sinusoidal actions so `lerobot-record` can exercise the full
Robot interface without a human teleoperator or a physical input device:

    value_i(t) = offset_i + amplitude_i * sin(2*pi*t / period_i + phase_i)

`lerobot-record --teleop.type=scripted --teleop.keys='[x.vel,y.vel,theta.vel]' ...`

It is generic over any robot action keys (chassis velocity, arm joints, ...)
and is meant to be replaced by the real teleoperator (e.g. Wang's主从臂/空间定位
插件) once available; the recorded dataset format is identical.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

from lerobot.teleoperators.config import TeleoperatorConfig
from lerobot.teleoperators.teleoperator import Teleoperator

__all__ = ["ScriptedTeleop", "ScriptedTeleopConfig"]


@TeleoperatorConfig.register_subclass("scripted")
@dataclass
class ScriptedTeleopConfig(TeleoperatorConfig):
    """Sinusoidal action generator.

    All list fields must have the same length as `keys`.
    - `amplitudes`: sine amplitude in the action's unit (m/s, rad, ...)
    - `periods`: oscillation period in seconds (must be > 0)
    - `phases`: phase offset in radians (default 0)
    - `offsets`: constant offset added after the sine (default 0)
    - `start_delay_s`: initial period emitting offsets only (t=0 state)
    """

    keys: list[str] = field(default_factory=lambda: ["x.vel", "y.vel", "theta.vel"])
    amplitudes: list[float] = field(default_factory=lambda: [0.15, 0.0, 0.3])
    periods: list[float] = field(default_factory=lambda: [8.0, 1.0, 10.0])
    phases: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    offsets: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    start_delay_s: float = 0.0

    def __post_init__(self) -> None:
        n = len(self.keys)
        if n == 0:
            raise ValueError("ScriptedTeleopConfig.keys must be non-empty")
        for name, var in (
            ("amplitudes", self.amplitudes),
            ("periods", self.periods),
        ):
            if len(var) != n:
                raise ValueError(f"ScriptedTeleopConfig.{name} must have {n} entries (one per key)")
        if len(self.phases) == 0:
            self.phases = [0.0] * n
        if len(self.offsets) == 0:
            self.offsets = [0.0] * n
        if len(self.phases) != n or len(self.offsets) != n:
            raise ValueError(f"ScriptedTeleopConfig phases/offsets must have {n} entries")
        if any(p <= 0 for p in self.periods):
            raise ValueError("ScriptedTeleopConfig.periods must all be positive")
        if self.start_delay_s < 0:
            raise ValueError("ScriptedTeleopConfig.start_delay_s must be non-negative")


class ScriptedTeleop(Teleoperator):
    config_class = ScriptedTeleopConfig
    name = "scripted"

    def __init__(self, config: ScriptedTeleopConfig) -> None:
        super().__init__(config)
        self.config = config
        self._connected = False
        self._t0 = 0.0

    def __str__(self) -> str:
        return f"ScriptedTeleop({self.id or self.name}, keys={self.config.keys})"

    @property
    def action_features(self) -> dict[str, type]:
        return {key: float for key in self.config.keys}

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        return True

    def connect(self, calibrate: bool = True) -> None:
        self._t0 = time.monotonic()
        self._connected = True

    def calibrate(self) -> None:
        return None

    def configure(self) -> None:
        return None

    def get_action(self) -> dict[str, Any]:
        t = max(0.0, time.monotonic() - self._t0 - self.config.start_delay_s)
        action: dict[str, float] = {}
        for i, key in enumerate(self.config.keys):
            if t <= 0.0 and self.config.start_delay_s > 0:
                action[key] = float(self.config.offsets[i])
            else:
                value = self.config.offsets[i] + self.config.amplitudes[i] * math.sin(
                    2.0 * math.pi * t / self.config.periods[i] + self.config.phases[i]
                )
                action[key] = float(value)
        return action

    def send_feedback(self, feedback: dict[str, Any]) -> None:
        return None

    def disconnect(self) -> None:
        self._connected = False
