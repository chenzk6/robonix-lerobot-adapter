"""Component registry: profile component name -> generic component class."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..transport.base import TransportBackend
from .arm import ArmComponent
from .base import Component
from .camera import CameraComponent
from .chassis import ChassisComponent
from .gripper import GripperComponent
from .imu import ImuComponent
from .quadruped import QuadrupedComponent

if TYPE_CHECKING:
    from ..profile import Profile

COMPONENT_REGISTRY: dict[str, type[Component]] = {
    "chassis": ChassisComponent,
    "quadruped": QuadrupedComponent,
    "arm": ArmComponent,
    "gripper": GripperComponent,
    "imu": ImuComponent,
}

__all__ = ["COMPONENT_REGISTRY", "build_components"]


def build_components(profile: "Profile", transport: TransportBackend) -> list[Component]:
    """Instantiate one generic component per component/camera declared in the profile."""
    components: list[Component] = []
    for name, spec in profile.components.items():
        cls = COMPONENT_REGISTRY.get(name)
        if cls is None:
            raise ValueError(
                f"profile component {name!r} has no registered component class "
                f"(known: {sorted(COMPONENT_REGISTRY)})"
            )
        components.append(cls(spec, transport))
    for cam_name, cam_spec in profile.cameras.items():
        components.append(CameraComponent(cam_spec, transport, name=cam_name))
    return components
