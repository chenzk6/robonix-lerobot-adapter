"""Direct gRPC caller for Robonix `rpc` contracts.

Robonix publishes every contract's gRPC stub (service name + method) through
Atlas ConnectCapability params. The generated `robonix_contracts_pb2` module
registers descriptors for all standard contract services; we look up the
service/method/input/output message types by name and call the provider's gRPC
endpoint directly, converting request/response dicts via protobuf JSON.

This gives `TransportBackend.rpc()` support for contracts such as:
  - robonix/primitive/chassis/move
  - robonix/primitive/quadruped/move, robonix/primitive/quadruped/posture
  - robonix/primitive/gripper/move|open|stop|info|grip
  - robonix/primitive/camera/snapshot|depth_snapshot (when provider uses gRPC)
"""

from __future__ import annotations

import logging
from typing import Any

from ..atlas_client import ATLAS  # also puts proto_gen/ on sys.path

logger = logging.getLogger(__name__)

try:  # registers all contract service/message descriptors in the default pool
    import robonix_contracts_pb2 as _contracts_pb2  # noqa: F401
    _GRPC_AVAILABLE = True
except Exception as _exc:  # noqa: BLE001
    _contracts_pb2 = None
    _GRPC_AVAILABLE = False
    logger.debug("robonix contract stubs unavailable: %s", _exc)


class GrpcRpcError(RuntimeError):
    pass


class GrpcRpcClient:
    def __init__(self) -> None:
        self._channels: dict[str, Any] = {}

    @property
    def available(self) -> bool:
        return _GRPC_AVAILABLE

    def _channel(self, endpoint: str):
        import grpc

        ch = self._channels.get(endpoint)
        if ch is None:
            ch = grpc.insecure_channel(
                endpoint,
                options=[("grpc.enable_http_proxy", 0)],
            )
            self._channels[endpoint] = ch
        return ch

    @staticmethod
    def _message_class(descriptor):
        from google.protobuf import message_factory

        if hasattr(message_factory, "GetMessageClass"):
            return message_factory.GetMessageClass(descriptor)
        return message_factory.MessageFactory().GetPrototype(descriptor)

    def invoke(
        self,
        endpoint: str,
        service_name: str,
        method_name: str,
        data: dict[str, Any] | None = None,
        timeout_s: float = 5.0,
    ) -> dict[str, Any]:
        if not _GRPC_AVAILABLE:
            raise GrpcRpcError("Robonix contract protobuf stubs are not importable")
        import grpc
        from google.protobuf import descriptor_pool
        from google.protobuf.json_format import MessageToDict, ParseDict

        if not service_name:
            raise GrpcRpcError("gRPC channel has no service_name")
        svc_full = service_name if service_name.startswith("robonix.") else f"robonix.contracts.{service_name}"
        method = method_name.split("/")[-1] if method_name else ""
        if not method:
            raise GrpcRpcError("gRPC channel has no method name")

        pool = descriptor_pool.Default()
        try:
            svc = pool.FindServiceByName(svc_full)
            md = svc.methods_by_name[method]
        except KeyError as exc:
            raise GrpcRpcError(f"service/method {svc_full}/{method} not found in contract descriptors") from exc

        req_cls = self._message_class(md.input_type)
        resp_cls = self._message_class(md.output_type)
        request = req_cls()
        if data:
            ParseDict(data, request, ignore_unknown_fields=False)

        channel = self._channel(endpoint)
        call = channel.unary_unary(
            f"/{svc_full}/{method}",
            request_serializer=lambda m: m.SerializeToString(),
            response_deserializer=resp_cls.FromString,
        )
        try:
            response = call(request, timeout=timeout_s)
        except grpc.RpcError as exc:
            raise GrpcRpcError(
                f"gRPC {svc_full}/{method} to {endpoint} failed: {getattr(exc, 'code', lambda: '')()} "
                f"{getattr(exc, 'details', lambda: '')()}"
            ) from exc

        try:
            return MessageToDict(
                response,
                preserving_proto_field_name=True,
                always_print_fields_with_no_presence=True,
            )
        except TypeError:
            return MessageToDict(response, preserving_proto_field_name=True)

    def close(self) -> None:
        for ch in self._channels.values():
            try:
                ch.close()
            except Exception:  # noqa: BLE001
                pass
        self._channels.clear()


_DEFAULT_RPC_CLIENT = GrpcRpcClient()


def atlas_grpc_rpc(
    consumer_id: str,
    provider_id: str,
    contract_id: str,
    data: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Open an Atlas channel over gRPC for `contract_id` and invoke its method."""
    channel = ATLAS.connect_capability(
        consumer_id=consumer_id,
        provider_id=provider_id,
        contract_id=contract_id,
        transport="grpc",
    )
    try:
        params = channel.params
        service_name = getattr(params, "service_name", "") or ""
        method_name = getattr(params, "method", "") or ""
        if not service_name or not method_name:
            raise GrpcRpcError(
                f"provider '{provider_id}' contract '{contract_id}' gRPC params missing service/method: {params!r}"
            )
        return _DEFAULT_RPC_CLIENT.invoke(channel.endpoint, service_name, method_name, data, timeout_s)
    finally:
        try:
            channel.close()
        except Exception:  # noqa: BLE001
            pass
