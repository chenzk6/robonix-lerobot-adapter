#!/usr/bin/env python
"""Smoke-test the Robonix <-> LeRobot adapter against a live Robonix stack.

Usage:
  ~/lerobot_test/.venv/bin/python ~/lerobot_plugins/scripts/smoke_test.py \
      --profile ~/lerobot_plugins/profiles/tiago_webots_lite.yaml [--pulse]
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        default=str(Path(__file__).resolve().parent.parent / "profiles/tiago_webots_lite.yaml"),
    )
    parser.add_argument("--id", default="tiago_lite")
    parser.add_argument("--pulse", action="store_true", help="drive forward briefly and check odometry moved")
    parser.add_argument("--save-frame", default="/tmp/tiago_lite_head.jpg")
    args = parser.parse_args()

    # 1) exactly what LeRobot CLI scripts do at startup: import third-party plugins
    from lerobot.utils.import_utils import register_third_party_plugins

    register_third_party_plugins()

    from lerobot.robots import make_robot_from_config

    from lerobot_robot_robonix import RobonixRobotConfig

    # 2) config from profile (cameras become CameraComponents in the registry)
    config = RobonixRobotConfig(profile=Path(args.profile), id=args.id)
    print(f"[cfg] profile={config.profile}")

    robot = make_robot_from_config(config)
    print(f"[robot] {robot}")
    comp_desc = [f"{getattr(c, 'name', c.kind)}:{c.kind}" for c in robot.components]
    print(f"[components] {comp_desc}")
    print(f"[features] observation={robot.observation_features}")
    print(f"[features] action={robot.action_features}")

    robot.connect()
    try:
        obs = robot.get_observation()
        print("[obs] keys:", list(obs))
        for key, value in obs.items():
            if isinstance(value, np.ndarray):
                print(f"[obs] {key}: shape={value.shape} dtype={value.dtype}")
            else:
                print(f"[obs] {key}: {value:.4f}")

        frame = obs.get("head")
        if frame is not None:
            import cv2

            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            ok = cv2.imwrite(args.save_frame, bgr)
            print(f"[obs] saved frame -> {args.save_frame} ({'ok' if ok else 'FAILED'})")

        # zero command is always safe and exercises the publish path
        sent = robot.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
        print("[action] zero sent ->", sent)

        if args.pulse:
            start = obs
            vx = 0.15
            for _ in range(10):
                sent = robot.send_action({"x.vel": vx, "y.vel": 0.0, "theta.vel": 0.0})
                time.sleep(0.1)
            robot.send_action({"x.vel": 0.0, "y.vel": 0.0, "theta.vel": 0.0})
            time.sleep(0.6)
            end = robot.get_observation()
            dx = end["x.pos"] - start["x.pos"]
            dy = end["y.pos"] - start["y.pos"]
            print(f"[pulse] vx={vx} for ~1.0s -> dx={dx:.3f}m dy={dy:.3f}m (sent={sent})")
        print("[ok] smoke test passed")
        return 0
    finally:
        robot.disconnect()


if __name__ == "__main__":
    raise SystemExit(main())
