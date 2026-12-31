"""LeRobot robot config for a Robonix embodiment profile."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from lerobot.cameras import CameraConfig
from lerobot.robots.config import RobotConfig

from .profile import Profile, load_profile

__all__ = ["RobonixRobotConfig"]


@RobotConfig.register_subclass("robonix")
@dataclass
class RobonixRobotConfig(RobotConfig):
    """`--robot.type=robonix --robot.profile=profiles/<embodiment>.yaml`.

    Profile `cameras:` are instantiated as `CameraComponent`s inside the
    generic component layer (through the profile's transport backend), so
    `self.cameras` only needs to hold any *extra* LeRobot-native cameras passed
    explicitly on the CLI (e.g. a local OpenCV camera).
    """

    profile: Path = Path("")  # required at runtime; empty default keeps draccus happy
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
    # Optional 研A2 guard: refuse to dispatch an action if the latest
    # observation is older than this many seconds (None disables the check).
    max_observation_age_s: float | None = None

    def __post_init__(self) -> None:
        if not str(self.profile).strip():
            raise ValueError("RobonixRobotConfig requires 'profile' (path to a profile YAML)")
        self.profile = Path(self.profile).expanduser().resolve()
        self._profile_obj: Profile = load_profile(self.profile)
        if self.max_observation_age_s is not None and self.max_observation_age_s <= 0:
            raise ValueError("max_observation_age_s must be positive when set")
        super().__post_init__()
