"""MCP (streamable HTTP JSON-RPC) caller for Robonix `rpc` contracts.

Robonix providers often expose discrete rpc contracts as FastMCP tools, e.g.
Lite3 `chassis/posture`, `chassis/move`, `camera/snapshot`. Per
`robonix_api/tool.py`, the MCP tool name is the last segment of the contract
id (`contract_id.rsplit("/", 1)[-1]`) and arguments are the flattened input
message fields (same dict shape as the gRPC request).

This module implements a small Streamable-HTTP MCP client using `httpx`
(initialize -> notifications/initialized -> tools/call) with per-endpoint
session caching. It is intentionally used only for low-rate rpc calls; ROS 2
topics remain the path for high-rate observations/actions.
"""

from __future__ import annotations

import json
import logging
import threading
from typing import Any

from ..atlas_client import ATLAS  # also puts proto_gen/ on sys.path

logger = logging.getLogger(__name__)

_PROTOCOL_VERSION = "2025-03-26"


class McpRpcError(RuntimeError):
    pass


def _is_session_error(exc: Exception) -> bool:
    text = str(exc).lower()
    return any(k in text for k in ("session", "not initialized", "404", "400 bad request"))


class McpRpcClient:
    """Minimal Streamable-HTTP MCP client (httpx based)."""

    def __init__(self, timeout_s: float = 5.0) -> None:
        self.timeout_s = timeout_s
        self._sessions: dict[str, tuple[Any, str | None]] = {}
        self._lock = threading.RLock()
        self._next_id = 1

    # -- low-level HTTP ----------------------------------------------------

    @staticmethod
    def _headers(session_id: str | None = None, *, initialized: bool = False) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        if initialized:
            headers["MCP-Protocol-Version"] = _PROTOCOL_VERSION
        return headers

    @staticmethod
    def _read_sse_response(resp, expect_id: int | None) -> dict[str, Any] | None:
        data_lines: list[str] = []
        other_messages: list[dict[str, Any]] = []

        def flush() -> dict[str, Any] | None:
            if not data_lines:
                return None
            payload = "\n".join(data_lines)
            data_lines.clear()
            try:
                msg = json.loads(payload)
            except json.JSONDecodeError:
                return None
            if not isinstance(msg, dict):
                return None
            if expect_id is not None and msg.get("id") == expect_id:
                return msg
            if expect_id is None:
                return msg
            other_messages.append(msg)
            return None

        for raw_line in resp.iter_lines():
            line = raw_line.decode("utf-8", "replace") if isinstance(raw_line, bytes) else str(raw_line)
            if line == "":
                hit = flush()
                if hit is not None:
                    return hit
                continue
            if line.startswith(":"):
                continue
            if line.lower().startswith("data:"):
                data_lines.append(line[5:].lstrip())
        hit = flush()
        if hit is not None:
            return hit
        if other_messages:
            return other_messages[0]
        return None

    def _post_jsonrpc(
        self,
        client,
        endpoint: str,
        message: dict[str, Any],
        session_id: str | None,
        timeout_s: float,
        *,
        initialized: bool = False,
    ) -> tuple[dict[str, Any] | None, str | None, int]:
        headers = self._headers(session_id, initialized=initialized)
        expect_id = message.get("id")
        with client.stream("POST", endpoint, json=message, headers=headers, timeout=timeout_s) as resp:
            sid = resp.headers.get("mcp-session-id") or session_id
            status = resp.status_code
            if status >= 400:
                body = resp.read().decode("utf-8", "replace")
                raise McpRpcError(f"MCP HTTP {status} from {endpoint}: {body[:300]}")
            ctype = (resp.headers.get("content-type") or "").lower()
            if "text/event-stream" in ctype:
                return self._read_sse_response(resp, expect_id), sid, status
            raw = resp.read().decode("utf-8", "replace").strip()
            if not raw:
                return None, sid, status
            try:
                return json.loads(raw), sid, status
            except json.JSONDecodeError as exc:
                raise McpRpcError(f"MCP non-JSON response from {endpoint}: {raw[:200]}") from exc

    # -- session lifecycle -------------------------------------------------

    def _new_session(self, endpoint: str, timeout_s: float) -> tuple[Any, str | None]:
        try:
            import httpx
        except ImportError as exc:  # pragma: no cover
            raise McpRpcError("httpx is required for MCP transport (pip install httpx)") from exc
        client = httpx.Client(timeout=httpx.Timeout(timeout_s), trust_env=False, follow_redirects=True)
        try:
            msg = {
                "jsonrpc": "2.0",
                "id": self._new_id(),
                "method": "initialize",
                "params": {
                    "protocolVersion": _PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "lerobot-robot-robonix", "version": "0.1.0"},
                },
            }
            response, sid, _status = self._post_jsonrpc(client, endpoint, msg, None, timeout_s)
            if response is None or "error" in response:
                raise McpRpcError(f"MCP initialize failed at {endpoint}: {response}")
            # Required client notification (no id; server replies 202)
            notif = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            self._post_jsonrpc(client, endpoint, notif, sid, timeout_s, initialized=True)
            return client, sid
        except Exception:
            client.close()
            raise

    def _new_id(self) -> int:
        with self._lock:
            self._next_id += 1
            return self._next_id

    def _drop_session(self, endpoint: str) -> None:
        with self._lock:
            entry = self._sessions.pop(endpoint, None)
        if entry is not None:
            try:
                entry[0].close()
            except Exception:  # noqa: BLE001
                pass

    # -- result decoding ---------------------------------------------------

    @staticmethod
    def _unwrap_tool_result(result: Any) -> dict[str, Any]:
        if not isinstance(result, dict):
            return {"result": result}
        if result.get("isError"):
            texts = [
                str(item.get("text", ""))
                for item in (result.get("content") or [])
                if isinstance(item, dict) and item.get("type") == "text"
            ]
            raise McpRpcError("MCP tool error: " + (" ".join(texts) or str(result)))
        # Robonix FastMCP returns the provider's JSON as content[].text; some
        # servers also populate structuredContent (wrapped as {"result": ...}).
        fallback: dict[str, Any] | None = None
        for item in result.get("content") or []:
            if isinstance(item, dict) and item.get("type") == "text":
                text = str(item.get("text", ""))
                try:
                    parsed = json.loads(text)
                except json.JSONDecodeError:
                    fallback = {"content": text}
                    continue
                if isinstance(parsed, dict):
                    return parsed
                fallback = {"result": parsed}
        structured = result.get("structuredContent")
        if isinstance(structured, dict):
            if set(structured) == {"result"} and isinstance(structured["result"], dict):
                return structured["result"]
            return structured
        if fallback is not None:
            return fallback
        return result

    # -- public API --------------------------------------------------------

    def call_tool(
        self,
        endpoint: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        timeout = self.timeout_s if timeout_s is None else timeout_s
        args = arguments or {}
        with self._lock:
            for attempt in (1, 2):
                entry = self._sessions.get(endpoint)
                if entry is None:
                    entry = self._new_session(endpoint, timeout)
                    self._sessions[endpoint] = entry
                client, sid = entry
                msg = {
                    "jsonrpc": "2.0",
                    "id": self._new_id(),
                    "method": "tools/call",
                    "params": {"name": tool_name, "arguments": args},
                }
                try:
                    response, _sid, _status = self._post_jsonrpc(
                        client, endpoint, msg, sid, timeout, initialized=True
                    )
                    if response is None:
                        raise McpRpcError(f"MCP tools/call {tool_name} on {endpoint} returned an empty response")
                    if "error" in response:
                        raise McpRpcError(f"MCP tools/call {tool_name} failed: {response['error']}")
                    return self._unwrap_tool_result(response.get("result"))
                except McpRpcError as exc:
                    if attempt == 1 and _is_session_error(exc):
                        logger.debug("MCP session for %s expired (%s); re-initializing", endpoint, exc)
                        self._drop_session(endpoint)
                        continue
                    raise
                except Exception as exc:  # noqa: BLE001
                    if attempt == 1:
                        logger.debug("MCP call to %s failed (%s); retrying with a new session", endpoint, exc)
                        self._drop_session(endpoint)
                        continue
                    raise McpRpcError(f"MCP call {tool_name} to {endpoint} failed: {exc}") from exc
        raise McpRpcError(f"MCP call {tool_name} to {endpoint} failed after retries")

    def close(self) -> None:
        with self._lock:
            endpoints = list(self._sessions)
        for ep in endpoints:
            self._drop_session(ep)


_DEFAULT_MCP_CLIENT = McpRpcClient()


def atlas_mcp_rpc(
    consumer_id: str,
    provider_id: str,
    contract_id: str,
    data: dict[str, Any] | None = None,
    timeout_s: float = 5.0,
) -> dict[str, Any]:
    """Open an Atlas channel over MCP for `contract_id` and call its tool."""
    channel = ATLAS.connect_capability(
        consumer_id=consumer_id,
        provider_id=provider_id,
        contract_id=contract_id,
        transport="mcp",
    )
    try:
        endpoint = channel.endpoint
        params = channel.params
        schema_raw = getattr(params, "input_schema_json", "") or "{}"
        try:
            schema = json.loads(schema_raw) if isinstance(schema_raw, str) else (schema_raw or {})
        except json.JSONDecodeError:
            schema = {}
        required = schema.get("required") or [] if isinstance(schema, dict) else []
        missing = [k for k in required if k not in (data or {})]
        if missing:
            raise McpRpcError(
                f"contract '{contract_id}' MCP tool requires missing argument(s) {missing} "
                f"(schema required: {required})"
            )
        tool_name = contract_id.rsplit("/", 1)[-1]
        return _DEFAULT_MCP_CLIENT.call_tool(endpoint, tool_name, data or {}, timeout_s=timeout_s)
    finally:
        try:
            channel.close()
        except Exception:  # noqa: BLE001
            pass
