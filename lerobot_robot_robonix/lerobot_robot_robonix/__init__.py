"""Robonix robot plugin for LeRobot (auto-discovered as `lerobot_robot_robonix`).

Exports `RobonixRobotConfig` and `RobonixRobot`; LeRobot's third-party plugin
loader imports this package and registers `--robot.type=robonix`.
"""

from .components import (
    COMPONENT_REGISTRY,
    ActionInterpolator,
    ArmComponent,
    CameraComponent,
    ChassisComponent,
    Component,
    ComponentError,
    GripperComponent,
    ImuComponent,
    QuadrupedComponent,
    ScalarChannel,
    StaleObservationError,
    TimeRateLimiter,
    build_components,
    interpolate_action,
)
from .config_robonix import RobonixRobotConfig
from .profile import Profile, ProfileError, load_profile
from .robot import RobonixRobot
from .teleoperators import ScriptedTeleop, ScriptedTeleopConfig
from .transport import (
    Ros2BridgeBackend,
    Ros2DockerBridgeBackend,
    TransportBackend,
    TransportError,
    build_transport,
)

__all__ = [
    "ActionInterpolator",
    "COMPONENT_REGISTRY",
    "ArmComponent",
    "CameraComponent",
    "ChassisComponent",
    "Component",
    "ComponentError",
    "StaleObservationError",
    "TimeRateLimiter",
    "interpolate_action",
    "GripperComponent",
    "ImuComponent",
    "Profile",
    "ProfileError",
    "QuadrupedComponent",
    "RobonixRobot",
    "RobonixRobotConfig",
    "Ros2BridgeBackend",
    "ScriptedTeleop",
    "ScriptedTeleopConfig",
    "Ros2DockerBridgeBackend",
    "ScalarChannel",
    "TransportBackend",
    "TransportError",
    "build_components",
    "build_transport",
    "load_profile",
]
