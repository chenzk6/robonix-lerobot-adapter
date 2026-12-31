"""ROS 2 transport backend: Atlas channel + out-of-process ROS 2 bridge.

Backends:
  - ``docker_exec``      : the bridge runs inside a container via `docker exec`
                           (Webots simulation on WSL, container `robonix_tiago_sim`).
  - ``local_subprocess`` : the bridge runs as a local subprocess using a
                           ROS-capable Python (`transport.ros2.python`), e.g. a
                           real robot host with native ROS 2.
"""

from __future__ import annotations

import logging
from typing import Any

from ..atlas_client import connect_ros2
from ..ros2_bridge import RosBridge, close_bridge, get_bridge
from .base import PublicationHandle, SubscriptionHandle, TransportBackend, TransportError

logger = logging.getLogger(__name__)


class Ros2SubscriptionHandle(SubscriptionHandle):
    def __init__(self, bridge: RosBridge, sub_id: str, endpoint: str, channel: Any) -> None:
        self._bridge = bridge
        self._sub_id = sub_id
        self.endpoint = endpoint
        self._channel = channel
        self._closed = False

    def latest(self) -> tuple[dict[str, Any] | None, int, float | None]:
        return self._bridge.latest(self._sub_id)

    def wait_for_new(self, after_seq: int = 0, timeout_s: float = 5.0) -> tuple[dict[str, Any], int]:
        return self._bridge.wait_for_new(self._sub_id, after_seq=after_seq, timeout_s=timeout_s)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._bridge.unsubscribe(self._sub_id)
        try:
            self._channel.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("closing subscription channel failed: %s", exc)


class Ros2PublicationHandle(PublicationHandle):
    def __init__(
        self,
        bridge: RosBridge,
        pub_id: str,
        endpoint: str,
        msg_type: str,
        qos: str,
        channel: Any,
    ) -> None:
        self._bridge = bridge
        self._pub_id = pub_id
        self.endpoint = endpoint
        self._msg_type = msg_type
        self._qos = qos
        self._channel = channel
        self._closed = False

    def publish(self, data: dict[str, Any]) -> None:
        self._bridge.publish(self._pub_id, self._msg_type, self.endpoint, data, self._qos)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._channel.close()
        except Exception as exc:  # noqa: BLE001
            logger.debug("closing publication channel failed: %s", exc)


class Ros2BridgeBackend(TransportBackend):
    """ROS 2 topics reached through `ros2_bridge.py` + in-container/process bridge.

    Also exposes direct gRPC RPC support for `rpc` contracts (chassis/move,
    gripper/*, quadruped/*, camera/snapshot when exposed over gRPC).
    """

    supported_transports = ("ros2", "grpc", "mcp")
    supports_rpc = True

    def __init__(
        self,
        backend: str = "docker_exec",
        container: str = "",
        setup: str = "/opt/ros/humble/setup.bash",
        python: str = "python3",
        env: dict[str, str] | None = None,
        grpc_timeout_s: float = 5.0,
        mcp_timeout_s: float = 5.0,
        mcp_enabled: bool = True,
        host: str = "",
        user: str = "",
        port: int = 22,
        identity_file: str = "",
        control_path: str = "",
    ) -> None:
        if backend not in ("docker_exec", "local_subprocess", "ssh"):
            raise ValueError(f"unsupported ROS 2 transport backend {backend!r}")
        self.backend = backend
        self.name = f"ros2_{backend}"
        self.container = container
        self.setup = setup
        self.python = python
        self.env = {str(k): str(v) for k, v in (env or {}).items()}
        self.host = host
        self.user = user
        self.port = int(port)
        self.identity_file = identity_file
        self.control_path = control_path
        self.grpc_timeout_s = float(grpc_timeout_s)
        self.mcp_timeout_s = float(mcp_timeout_s)
        self.mcp_enabled = bool(mcp_enabled)
        if not self.mcp_enabled:
            self.supported_transports = ("ros2", "grpc")
        self._handles: list[SubscriptionHandle | PublicationHandle] = []
        self._closed = False

    def _bridge(self) -> RosBridge:
        return get_bridge(
            backend=self.backend,
            container=self.container,
            setup=self.setup,
            python=self.python,
            env=self.env,
            host=self.host,
            user=self.user,
            port=self.port,
            identity_file=self.identity_file,
            control_path=self.control_path,
        )

    def open_subscription(
        self,
        consumer_id: str,
        provider_id: str,
        contract_id: str,
        msg_type: str,
        qos: str = "reliable",
    ) -> SubscriptionHandle:
        channel = connect_ros2(consumer_id, provider_id, contract_id)
        sub_id = f"{consumer_id}:{contract_id}"
        try:
            bridge = self._bridge()
            bridge.subscribe(sub_id, msg_type, channel.endpoint, qos)
        except Exception:
            channel.close()
            raise
        handle = Ros2SubscriptionHandle(bridge, sub_id, channel.endpoint, channel)
        self._handles.append(handle)
        return handle

    def open_publication(
        self,
        consumer_id: str,
        provider_id: str,
        contract_id: str,
        msg_type: str,
        qos: str = "reliable",
    ) -> PublicationHandle:
        channel = connect_ros2(consumer_id, provider_id, contract_id)
        pub_id = f"{consumer_id}:{contract_id}"
        try:
            bridge = self._bridge()
        except Exception:
            channel.close()
            raise
        handle = Ros2PublicationHandle(bridge, pub_id, channel.endpoint, msg_type, qos, channel)
        self._handles.append(handle)
        return handle

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        for handle in self._handles:
            try:
                handle.close()
            except Exception as exc:  # noqa: BLE001
                logger.debug("closing handle failed: %s", exc)
        self._handles.clear()
        close_bridge(
            backend=self.backend,
            container=self.container,
            setup=self.setup,
            python=self.python,
            env=self.env,
            host=self.host,
            user=self.user,
            port=self.port,
            identity_file=self.identity_file,
            control_path=self.control_path,
        )

    # -- rpc ---------------------------------------------------------------

    def rpc(
        self,
        consumer_id: str,
        provider_id: str,
        contract_id: str,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        """Route an rpc contract to gRPC or MCP depending on provider transports."""
        from ..atlas_client import ATLAS, transport_name

        caps = ATLAS.find_capability(contract_id=contract_id, provider_id=provider_id)
        available = {transport_name(c.transport) for c in caps}
        if not available:
            raise TransportError(
                f"provider '{provider_id}' has no capability for contract '{contract_id}'"
            )
        errors: list[str] = []
        if "grpc" in available and "grpc" in self.supported_transports:
            try:
                from .grpc_rpc import atlas_grpc_rpc

                return atlas_grpc_rpc(
                    consumer_id, provider_id, contract_id, data, timeout_s=self.grpc_timeout_s
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"grpc: {exc}")
        if "mcp" in available and "mcp" in self.supported_transports:
            try:
                from .mcp_rpc import atlas_mcp_rpc

                return atlas_mcp_rpc(
                    consumer_id, provider_id, contract_id, data, timeout_s=self.mcp_timeout_s
                )
            except Exception as exc:  # noqa: BLE001
                errors.append(f"mcp: {exc}")
        if errors:
            raise TransportError(
                f"all supported transports failed for provider '{provider_id}' contract "
                f"'{contract_id}': {'; '.join(errors)}"
            )
        raise TransportError(
            f"provider '{provider_id}' contract '{contract_id}' is available over "
            f"{sorted(available)}, but backend supports {list(self.supported_transports)}"
        )


# Backwards-compatible alias for the original docker-only class name.
Ros2DockerBridgeBackend = Ros2BridgeBackend
