#!/usr/bin/env python
"""Validate a Robonix <-> LeRobot embodiment profile.

Offline (default): schema/profile validation + generated LeRobot features.
Live (--live): also check every required (provider, contract, transport)
against the running Robonix stack via Atlas (研 A1) WITHOUT connecting any
sensor/actuator channels.

Usage:
  python scripts/validate_profile.py --profile profiles/tiago_webots_lite.yaml
  python scripts/validate_profile.py --profile profiles/new_body.yaml --live
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from lerobot_robot_robonix import ProfileError, build_components, build_transport, load_profile


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--live", action="store_true", help="also check contracts against live Atlas")
    args = parser.parse_args()

    try:
        profile = load_profile(args.profile)
    except ProfileError as exc:
        print(f"[FAIL] profile: {exc}", file=sys.stderr)
        return 1

    tr_spec = profile.transport
    print(f"[profile] {profile.path}")
    print(f"[profile] embodiment = {profile.embodiment}")
    print(f"[profile] transport  = backend={tr_spec.backend} container={tr_spec.container!r} "
          f"setup={tr_spec.setup} python={tr_spec.python}")

    transport = build_transport(tr_spec)
    components = build_components(profile, transport)

    print(f"[components] {len(components)}")
    obs_features: dict = {}
    act_features: dict = {}
    for comp in components:
        name = getattr(comp, "name", comp.spec.provider if hasattr(comp, "spec") else "")
        print(f"  - {comp.kind}: {name} (provider={getattr(getattr(comp, 'spec', None), 'provider', '?')})")
        obs_features.update(comp.observation_features)
        act_features.update(comp.action_features)

    print("[observation_features]")
    for key, value in obs_features.items():
        print(f"  - {key}: {value}")
    print("[action_features]")
    for key, value in act_features.items():
        print(f"  - {key}: {value}")
    if not act_features:
        print("  (none — observation-only embodiment)")

    print("[required contracts]")
    for req in profile.required_contracts():
        print(f"  - [{req.component}] provider={req.provider_id} contract={req.contract_id} "
              f"transports={list(req.transports)}")

    if args.live:
        from lerobot_robot_robonix.atlas_client import ContractMismatch, check_profile_contracts

        try:
            check_profile_contracts(profile, transport.supported_transports)
        except ContractMismatch as exc:
            print(f"[FAIL] live contract check:\n{exc}", file=sys.stderr)
            return 2
        except Exception as exc:  # noqa: BLE001
            print(f"[FAIL] could not query Atlas: {exc}", file=sys.stderr)
            return 3
        print("[live] all required contracts are registered with a usable transport")

    print("[OK] profile is valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
