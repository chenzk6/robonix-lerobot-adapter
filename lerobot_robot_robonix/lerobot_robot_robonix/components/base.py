"""Generic component layer: base class, declarative scalar mapping, unit helpers.

Every Robonix primitive family in the interface catalog (chassis, quadruped,
arm, gripper, imu, camera) is adapted by exactly one component class. The same
class serves every body whose profile enables that component; body-specific
differences live in `profile.py` specs and the `ScalarChannel` declarations.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..transport.base import CapabilityRequirement, TransportBackend


class ComponentError(RuntimeError):
    """Raised for component-level mapping / state / command failures."""


# dimension -> canonical unit -> {accepted unit: factor to canonical}
_UNITS: dict[str, dict[str, float]] = {
    "angle": {"rad": 1.0, "deg": math.pi / 180.0},
    "length": {"m": 1.0, "mm": 0.001, "cm": 0.01},
    "linear_velocity": {"m/s": 1.0, "mm/s": 0.001, "cm/s": 0.01},
    "angular_velocity": {"rad/s": 1.0, "deg/s": math.pi / 180.0},
    "acceleration": {"m/s^2": 1.0, "m/s2": 1.0, "g": 9.80665},
    "normalized": {"": 1.0, "1": 1.0, "normalized": 1.0, "ratio": 1.0},
}

_UNIT_ALIASES = {
    "": "",
    "1": "1",
    "rad": "rad",
    "radian": "rad",
    "radians": "rad",
    "deg": "deg",
    "degree": "deg",
    "degrees": "deg",
    "m": "m",
    "meter": "m",
    "meters": "m",
    "metre": "m",
    "metres": "m",
    "mm": "mm",
    "millimeter": "mm",
    "millimeters": "mm",
    "cm": "cm",
    "m/s": "m/s",
    "mps": "m/s",
    "mm/s": "mm/s",
    "cm/s": "cm/s",
    "rad/s": "rad/s",
    "deg/s": "deg/s",
    "m/s^2": "m/s^2",
    "m/s2": "m/s^2",
    "g": "g",
    "normalized": "normalized",
    "ratio": "normalized",
}


def normalize_unit(unit: str | None) -> str:
    key = str(unit or "").strip().lower()
    if key not in _UNIT_ALIASES:
        raise ComponentError(f"unknown unit {unit!r}")
    return _UNIT_ALIASES[key]


def unit_factor(unit: str | None, dimension: str) -> float:
    """Multiplier converting `unit` to the canonical unit of `dimension`."""
    if dimension not in _UNITS:
        raise ComponentError(f"unknown physical dimension {dimension!r}")
    norm = normalize_unit(unit)
    factors = _UNITS[dimension]
    if norm not in factors:
        raise ComponentError(
            f"unit {unit!r} is not a {dimension} unit (accepted: {sorted(k for k in factors if k)})"
        )
    return factors[norm]


def clip(value: float, limits: tuple[float, float] | None) -> float:
    if limits is None:
        return value
    lo, hi = limits
    return max(lo, min(hi, value))


def rate_limit(target: float, current: float, max_relative: float | None) -> float:
    """Clamp target to current +/- max_relative (per-command delta bound)."""
    if max_relative is None:
        return target
    delta = target - current
    delta = max(-max_relative, min(max_relative, delta))
    return current + delta


@dataclass
class ScalarChannel:
    """Declarative mapping between one Robonix scalar and one LeRobot key.

    `to_canonical` converts a provider reading into the adapter's canonical
    unit (rad / m / m/s / rad/s / normalized). `from_canonical` is the inverse
    used on commands. `scale`/`offset` are applied AFTER unit conversion.
    """

    lerobot_key: str
    provider_name: str | None = None
    provider_index: int | None = None
    unit: str = "rad"
    scale: float = 1.0
    offset: float = 0.0
    limits: tuple[float, float] | None = None  # canonical-unit command limits
    max_relative: float | None = None          # canonical-unit per-command delta
    dimension: str = "angle"

    def __post_init__(self) -> None:
        if self.scale == 0:
            raise ComponentError(f"{self.lerobot_key}: scale must be non-zero")
        # validate unit/dimension eagerly
        unit_factor(self.unit, self.dimension)
        if self.limits is not None and self.limits[0] > self.limits[1]:
            raise ComponentError(f"{self.lerobot_key}: limits {self.limits} are reversed")

    def to_canonical(self, raw: float) -> float:
        return float(raw) * unit_factor(self.unit, self.dimension) * self.scale + self.offset

    def from_canonical(self, value: float) -> float:
        return (float(value) - self.offset) / (unit_factor(self.unit, self.dimension) * self.scale)

    def clamp(self, value: float) -> float:
        return clip(value, self.limits)


class Component(ABC):
    """Base class for all embodiment components.

    Subclasses:
    - declare their contracts via `capability_requirements()` (used by the A1
      profile-vs-Atlas check before binding);
    - expose LeRobot feature dicts via `observation_features` / `action_features`;
    - implement `bind()` using only `TransportBackend` handles;
    - implement `read_state()` / `command()` / `stop()` / `close()`.
    """

    kind: str = "component"

    def __init__(self, spec: Any, transport: TransportBackend) -> None:
        self.spec = spec
        self.transport = transport
        self._bound = False

    @abstractmethod
    def capability_requirements(self) -> list[CapabilityRequirement]: ...

    @property
    @abstractmethod
    def observation_features(self) -> dict[str, type | tuple]: ...

    @property
    @abstractmethod
    def action_features(self) -> dict[str, type | tuple]: ...

    @abstractmethod
    def bind(self, consumer_id: str) -> None: ...

    def read_state(self) -> dict[str, float]:
        raise ComponentError(f"{self.kind}: component has no state interface")

    def command(self, action: dict[str, float]) -> dict[str, float]:
        raise ComponentError(f"{self.kind}: component has no action interface")

    def stop(self) -> None:
        """Best-effort safe stop on disconnect."""

    @abstractmethod
    def close(self) -> None: ...


__all__ = [
    "Component",
    "ComponentError",
    "ScalarChannel",
    "clip",
    "normalize_unit",
    "rate_limit",
    "unit_factor",
]
