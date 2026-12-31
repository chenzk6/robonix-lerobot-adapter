"""Generic embodiment component layer (one component per Robonix primitive family)."""

from .arm import ArmComponent
from .base import Component, ComponentError, ScalarChannel, clip, normalize_unit, rate_limit, unit_factor
from .camera import CameraComponent
from .chassis import ChassisComponent
from .execution import ActionInterpolator, StaleObservationError, TimeRateLimiter, interpolate_action
from .gripper import GripperComponent
from .imu import ImuComponent
from .quadruped import QuadrupedComponent
from .registry import COMPONENT_REGISTRY, build_components

__all__ = [
    "ActionInterpolator",
    "ArmComponent",
    "COMPONENT_REGISTRY",
    "CameraComponent",
    "ChassisComponent",
    "Component",
    "ComponentError",
    "GripperComponent",
    "ImuComponent",
    "QuadrupedComponent",
    "ScalarChannel",
    "StaleObservationError",
    "TimeRateLimiter",
    "build_components",
    "clip",
    "interpolate_action",
    "normalize_unit",
    "rate_limit",
    "unit_factor",
]
