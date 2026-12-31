"""Transport abstraction: components talk to Robonix capabilities through this.

A `TransportBackend` turns a (provider_id, contract_id) pair into a live
subscription / publication / RPC handle. Components never import rclpy, Docker
or Atlas directly, so a different backend (in-process ROS 2, gRPC, MCP) can be
added without touching component code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class TransportError(RuntimeError):
    """Raised when a capability channel cannot be opened or used."""


@dataclass(frozen=True)
class CapabilityRequirement:
    """One capability a profile component depends on."""

    component: str
    provider_id: str
    contract_id: str
    transports: tuple[str, ...] = ("ros2",)


class SubscriptionHandle(ABC):
    """A `topic_out` stream; latest() is non-blocking, wait_for_new() blocks."""

    endpoint: str

    @abstractmethod
    def latest(self) -> tuple[dict[str, Any] | None, int, float | None]:
        """(data, seq, age_s) of the most recent message, or (None, 0, None)."""

    @abstractmethod
    def wait_for_new(self, after_seq: int = 0, timeout_s: float = 5.0) -> tuple[dict[str, Any], int]:
        """Block until a message with seq > after_seq arrives."""

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "SubscriptionHandle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class PublicationHandle(ABC):
    """A `topic_in` sink."""

    endpoint: str

    @abstractmethod
    def publish(self, data: dict[str, Any]) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    def __enter__(self) -> "PublicationHandle":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class TransportBackend(ABC):
    """Per-profile transport used by components and the robot."""

    name: str = ""
    supported_transports: tuple[str, ...] = ("ros2",)
    supports_rpc: bool = False

    @abstractmethod
    def open_subscription(
        self,
        consumer_id: str,
        provider_id: str,
        contract_id: str,
        msg_type: str,
        qos: str = "reliable",
    ) -> SubscriptionHandle: ...

    @abstractmethod
    def open_publication(
        self,
        consumer_id: str,
        provider_id: str,
        contract_id: str,
        msg_type: str,
        qos: str = "reliable",
    ) -> PublicationHandle: ...

    def rpc(
        self,
        consumer_id: str,
        provider_id: str,
        contract_id: str,
        data: dict[str, Any],
    ) -> dict[str, Any]:
        raise TransportError(
            f"transport backend {self.name!r} does not support rpc contracts (needed for {contract_id})"
        )

    @abstractmethod
    def close(self) -> None: ...
