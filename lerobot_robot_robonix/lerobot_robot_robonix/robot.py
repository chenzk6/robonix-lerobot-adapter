"""RobonixRobot: a profile-driven LeRobot `Robot` over Robonix capabilities."""

from __future__ import annotations

import logging
import time
from typing import Any

from lerobot.cameras.utils import make_cameras_from_configs
from lerobot.robots.robot import Robot
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from .atlas_client import check_profile_contracts
from .components import StaleObservationError, build_components
from .config_robonix import RobonixRobotConfig
from .profile import Profile
from .transport import build_transport

logger = logging.getLogger(__name__)

__all__ = ["RobonixRobot"]


class RobonixRobot(Robot):
    """One LeRobot Robot class for every Robonix body.

    The profile selects which capability components exist (chassis, quadruped,
    arm, gripper, imu) and how they map. `observation_features` /
    `action_features` are generated from that profile; the dataset layer then
    folds scalar keys into `observation.state` / `action` and camera keys into
    `observation.images.<name>`.
    """

    config_class = RobonixRobotConfig
    name = "robonix"
    # Record the action actually dispatched (after clipping/rate limiting),
    # matching the planning requirement "录制实际下发动作".
    record_sent_action = True

    def __init__(self, config: RobonixRobotConfig) -> None:
        super().__init__(config)
        self.config = config
        self.profile: Profile = config._profile_obj
        # Record the concrete embodiment in LeRobot dataset metadata (robot.json)
        # so datasets from different bodies remain distinguishable.
        self.robot_type = f"robonix.{self.profile.embodiment}"
        self.transport = build_transport(self.profile.transport)
        self.components = build_components(self.profile, self.transport)
        self.cameras = make_cameras_from_configs(config.cameras)
        self._connected = False
        self._last_observation_time: float | None = None

    def __str__(self) -> str:
        return f"RobonixRobot({self.profile.embodiment}, id={self.id})"

    # -- features (callable before connect) --------------------------------

    @property
    def observation_features(self) -> dict[str, type | tuple]:
        features: dict[str, type | tuple] = {}
        for component in self.components:
            features.update(component.observation_features)
        for name, cam in self.cameras.items():
            features[name] = (cam.height, cam.width, 3)
        return features

    @property
    def action_features(self) -> dict[str, type]:
        features: dict[str, type] = {}
        for component in self.components:
            features.update(component.action_features)
        return features

    @property
    def is_connected(self) -> bool:
        return self._connected

    @property
    def is_calibrated(self) -> bool:
        # Calibration lives in the Robonix providers / profile; nothing to do here.
        return True

    # -- lifecycle ---------------------------------------------------------

    def connect(self, calibrate: bool = True) -> None:
        if self._connected:
            raise DeviceAlreadyConnectedError(f"{self} is already connected.")

        # Research A1: verify the profile against the live Atlas catalog,
        # refusing explicitly instead of silently adapting.
        check_profile_contracts(self.profile, self.transport.supported_transports)

        consumer_id = f"lerobot.{self.id or self.profile.embodiment}"
        try:
            for component in self.components:
                component.bind(consumer_id)
            # Extra LeRobot-native cameras explicitly configured on the CLI
            # (profile cameras are already CameraComponents in self.components).
            for cam in self.cameras.values():
                cam.connect()
        except Exception:
            self._teardown(stopping=False)
            raise

        self.configure()
        self._connected = True
        logger.info("%s connected (consumer_id=%s)", self, consumer_id)

    def configure(self) -> None:
        # Device-level configuration belongs to the Robonix primitives.
        return None

    def calibrate(self) -> None:
        return None

    def get_observation(self) -> dict[str, Any]:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        obs: dict[str, Any] = {}
        for component in self.components:
            if component.observation_features:
                obs.update(component.read_state())
        for name, cam in self.cameras.items():
            cfg = getattr(cam, "config", None)
            max_age_ms = getattr(cfg, "max_frame_age_ms", 500) if cfg is not None else 500
            obs[name] = cam.read_latest(max_age_ms=max_age_ms)
        self._last_observation_time = time.monotonic()
        return obs

    def send_action(self, action: dict[str, Any]) -> dict[str, Any]:
        if not self._connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")
        # 研 A2: stale-observation guard (opt-in via --robot.max_observation_age_s).
        max_age = self.config.max_observation_age_s
        if max_age is not None:
            if self._last_observation_time is None:
                raise StaleObservationError(
                    "send_action called before any get_observation(); refusing to dispatch blind"
                )
            age = time.monotonic() - self._last_observation_time
            if age > max_age:
                raise StaleObservationError(
                    f"observation is {age:.3f}s old (> max_observation_age_s={max_age}); refusing stale action"
                )
        sent: dict[str, Any] = {}
        for component in self.components:
            if component.action_features:
                sent.update(component.command(action))
        return sent

    def _teardown(self, *, stopping: bool) -> None:
        if stopping:
            # Safety: bring actuated components to rest before dropping channels.
            for component in self.components:
                try:
                    component.stop()
                except Exception as exc:  # noqa: BLE001
                    logger.debug("component stop: %s", exc)
        for cam in self.cameras.values():
            try:
                cam.disconnect()
            except Exception as exc:  # noqa: BLE001
                logger.debug("camera disconnect: %s", exc)
        for component in self.components:
            try:
                component.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("component close: %s", exc)
        try:
            self.transport.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("transport close: %s", exc)

    def disconnect(self) -> None:
        if not self._connected:
            self._teardown(stopping=False)
            return
        self._teardown(stopping=True)
        self._connected = False
        logger.info("%s disconnected", self)
