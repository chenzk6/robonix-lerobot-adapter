"""Chassis component: `robonix/primitive/chassis` (odom + twist_in)."""

from __future__ import annotations

from .velocity import BaseVelocityComponent


class ChassisComponent(BaseVelocityComponent):
    kind = "chassis"
