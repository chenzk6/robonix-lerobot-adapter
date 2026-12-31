"""Transport layer for the Robonix <-> LeRobot adapter."""

from .base import (
    CapabilityRequirement,
    PublicationHandle,
    SubscriptionHandle,
    TransportBackend,
    TransportError,
)
from .ros2_docker import Ros2BridgeBackend, Ros2DockerBridgeBackend

__all__ = [
    "CapabilityRequirement",
    "PublicationHandle",
    "Ros2BridgeBackend",
    "Ros2DockerBridgeBackend",
    "SubscriptionHandle",
    "TransportBackend",
    "TransportError",
    "build_transport",
]


def build_transport(transport_spec) -> TransportBackend:
    """Instantiate the backend named in a profile's `transport.ros2.backend`."""
    backend = getattr(transport_spec, "backend", "docker_exec")
    if backend not in ("docker_exec", "local_subprocess", "ssh"):
        raise ValueError(
            f"unsupported transport backend {backend!r} "
            "(expected 'docker_exec', 'local_subprocess' or 'ssh')"
        )
    return Ros2BridgeBackend(
        backend=backend,
        container=getattr(transport_spec, "container", "") or "",
        setup=getattr(transport_spec, "setup", "/opt/ros/humble/setup.bash"),
        python=getattr(transport_spec, "python", "python3"),
        env=getattr(transport_spec, "env", None),
        grpc_timeout_s=getattr(transport_spec, "grpc_timeout_s", 5.0),
        mcp_timeout_s=getattr(transport_spec, "mcp_timeout_s", 5.0),
        mcp_enabled=getattr(transport_spec, "mcp_enabled", True),
        host=getattr(transport_spec, "host", "") or "",
        user=getattr(transport_spec, "user", "") or "",
        port=getattr(transport_spec, "port", 22),
        identity_file=getattr(transport_spec, "identity_file", "") or "",
        control_path=getattr(transport_spec, "control_path", "") or "",
    )
