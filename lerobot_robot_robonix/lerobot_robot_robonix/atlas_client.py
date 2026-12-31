"""Atlas capability discovery / channel binding for LeRobot adapters.

The adapter is a *consumer* in Robonix terms: it never talks to a vendor SDK,
only finds capabilities in Atlas and opens consumer->provider channels whose
endpoints the ROS 2 bridge then uses.
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

# Make our generated Atlas stubs (built against the venv's protobuf runtime)
# importable before robonix_api lazily imports `atlas_pb2`.
_PROTO_GEN = Path(__file__).resolve().parent / "proto_gen"
if str(_PROTO_GEN) not in sys.path:
    sys.path.insert(0, str(_PROTO_GEN))

try:
    from robonix_api import ATLAS
    from robonix_api.atlas_types import Channel, Transport
except ImportError as exc:  # pragma: no cover - environment problem
    raise ImportError(
        "robonix_api is required for lerobot_robot_robonix; install it with "
        "`uv pip install --no-deps -e /home/lorry/.local/share/robonix-console/robonix/pylib/robonix-api`"
    ) from exc

from .profile import Profile

logger = logging.getLogger(__name__)


class ContractMismatch(RuntimeError):
    """Profile requirements do not match what the live Robonix stack provides."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        bullet = "\n".join(f"  - {p}" for p in problems)
        super().__init__(f"embodiment contract check failed ({len(problems)} problem(s)):\n{bullet}")


@dataclass
class BoundCapability:
    provider_id: str
    contract_id: str
    endpoint: str
    channel: Channel

    def close(self) -> None:
        try:
            self.channel.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("closing channel %s failed: %s", self.channel.channel_id, exc)


_TRANSPORT_NAMES = {
    Transport.ROS2: "ros2",
    Transport.GRPC: "grpc",
    Transport.MCP: "mcp",
}


def _transport_name(t: Transport) -> str:
    return _TRANSPORT_NAMES.get(t, str(t).lower())


# Public alias for transport-layer routing code.
transport_name = _transport_name


def check_profile_contracts(
    profile: Profile, supported_transports: tuple[str, ...] = ("ros2",)
) -> None:
    """Verify every (provider, contract) the profile needs exists in Atlas over
    a transport the profile's backend can actually use.

    Raises ContractMismatch listing ALL problems (missing provider/contract,
    unsupported transport) instead of silently adapting (研 A1).
    """
    problems: list[str] = []
    supported = tuple(supported_transports)
    for req in profile.required_contracts():
        component = req.component
        provider_id = req.provider_id
        contract_id = req.contract_id
        allowed = tuple(t for t in req.transports if t in supported)
        if not allowed:
            problems.append(
                f"[{component}] contract '{contract_id}' on provider '{provider_id}' requires transport "
                f"{list(req.transports)}, but this backend supports {list(supported)}"
            )
            continue
        caps = ATLAS.find_capability(contract_id=contract_id, provider_id=provider_id)
        if not caps:
            # Distinguish "provider absent" from "contract absent on provider".
            provider_caps = ATLAS.find_capability(provider_id=provider_id)
            if not provider_caps:
                problems.append(
                    f"[{component}] provider '{provider_id}' is not registered in Atlas (need contract '{contract_id}')"
                )
            else:
                available = sorted({c.contract_id for c in provider_caps})
                problems.append(
                    f"[{component}] provider '{provider_id}' lacks contract '{contract_id}' "
                    f"(available: {available})"
                )
            continue
        matched = [c for c in caps if _transport_name(c.transport) in allowed]
        if not matched:
            actual = sorted({_transport_name(c.transport) for c in caps})
            problems.append(
                f"[{component}] provider '{provider_id}' contract '{contract_id}' is available over "
                f"{actual}, but this backend needs one of {list(allowed)}"
            )
    if problems:
        raise ContractMismatch(problems)


def connect_ros2(consumer_id: str, provider_id: str, contract_id: str) -> BoundCapability:
    """Open a consumer->provider channel and return its ROS 2 endpoint (topic)."""
    channel = ATLAS.connect_capability(
        consumer_id=consumer_id,
        provider_id=provider_id,
        contract_id=contract_id,
        transport="ros2",
    )
    logger.debug(
        "connected %s -> %s/%s endpoint=%s channel=%s",
        consumer_id, provider_id, contract_id, channel.endpoint, channel.channel_id,
    )
    return BoundCapability(
        provider_id=provider_id,
        contract_id=contract_id,
        endpoint=channel.endpoint,
        channel=channel,
    )
