"""Execution-time adaptation helpers (研 A2): rate limiting, interpolation, staleness.

These utilities are transport- and component-agnostic so any actuator component
can use them to reconcile LeRobot's control loop cadence with a provider's
actual command/feedback timing.
"""

from __future__ import annotations

import time
from typing import Mapping


class StaleObservationError(RuntimeError):
    """Raised when an action is about to be dispatched against a stale observation."""


def interpolate_action(
    start: Mapping[str, float], target: Mapping[str, float], alpha: float
) -> dict[str, float]:
    """Linear interpolation between two action dicts; alpha in [0, 1]."""
    a = max(0.0, min(1.0, float(alpha)))
    keys = set(start) | set(target)
    out: dict[str, float] = {}
    for key in keys:
        if key in start and key in target:
            s = float(start[key])
            t = float(target[key])
            out[key] = s + (t - s) * a
        elif key in target:
            out[key] = float(target[key])
        else:
            out[key] = float(start[key])
    return out


class TimeRateLimiter:
    """Scale a per-step `max_relative` delta by elapsed time.

    Semantics: `max_relative` is the maximum change allowed in ONE nominal
    control step (1 / control_freq). When the real elapsed time differs, the
    allowed delta scales with `dt * control_freq`, clamped to
    [MIN_STEPS, MAX_STEPS] nominal steps to avoid huge jumps or stalls.

    When `control_freq` is None the limiter is a no-op (factor 1.0), which keeps
    the old per-command semantics.
    """

    MIN_STEPS = 0.25
    MAX_STEPS = 4.0

    def __init__(self, control_freq: float | None = None) -> None:
        if control_freq is not None and control_freq <= 0:
            raise ValueError(f"control_freq must be positive, got {control_freq}")
        self.control_freq = control_freq
        self._last_time: float | None = None

    def step_scale(self, now: float | None = None) -> float:
        """Return the factor (in nominal control steps) and record this tick."""
        if self.control_freq is None:
            return 1.0
        t = time.monotonic() if now is None else now
        if self._last_time is None:
            steps = 1.0
        else:
            dt = max(0.0, t - self._last_time)
            steps = max(self.MIN_STEPS, min(self.MAX_STEPS, dt * self.control_freq))
        self._last_time = t
        return steps

    def allowed_delta(self, max_relative: float, now: float | None = None) -> float:
        return max_relative * self.step_scale(now)

    def reset(self) -> None:
        self._last_time = None


class ActionInterpolator:
    """Bounded linear interpolation for actions arriving slower than control_freq.

    Useful when a policy/chunk source produces targets at a lower rate than the
    robot control rate: call `set_target(target, duration_s=...)` when a new
    target arrives and `sample(now)` each control tick.
    """

    def __init__(self, control_freq: float, duration_s: float | None = None) -> None:
        if control_freq <= 0:
            raise ValueError(f"control_freq must be positive, got {control_freq}")
        self.control_freq = control_freq
        self.duration_s = duration_s if duration_s is not None else 1.0 / control_freq
        self._start: dict[str, float] | None = None
        self._target: dict[str, float] | None = None
        self._start_time: float = 0.0
        self._end_time: float = 0.0

    @property
    def target(self) -> dict[str, float] | None:
        return dict(self._target) if self._target is not None else None

    def set_target(
        self,
        target: Mapping[str, float],
        now: float | None = None,
        duration_s: float | None = None,
    ) -> None:
        t = time.monotonic() if now is None else now
        current = self.sample(now=t)
        self._start = current if current is not None else {k: float(v) for k, v in target.items()}
        self._target = {k: float(v) for k, v in target.items()}
        dur = self.duration_s if duration_s is None else duration_s
        self._start_time = t
        self._end_time = t + max(0.0, dur)

    def sample(self, now: float | None = None) -> dict[str, float] | None:
        if self._target is None:
            return None
        t = time.monotonic() if now is None else now
        if self._end_time <= self._start_time:
            return dict(self._target)
        alpha = (t - self._start_time) / (self._end_time - self._start_time)
        return interpolate_action(self._start or self._target, self._target, alpha)
