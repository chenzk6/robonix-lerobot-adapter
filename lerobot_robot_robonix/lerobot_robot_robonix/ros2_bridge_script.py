#!/usr/bin/env python3
"""ROS 2 side of the Robonix <-> LeRobot bridge.

Injected into the environment that owns the ROS 2 graph (for the Webots
example: the `robonix_tiago_sim` container via `docker exec`) and driven by
newline-delimited JSON on stdin/stdout. It never imports LeRobot or robonix_api.

Requests (stdin):
  {"op":"sub","id":..,"msg_type":"nav_msgs/Odometry","topic":"/odom","qos":"reliable"}
  {"op":"unsub","id":..}
  {"op":"pub","id":..,"msg_type":"geometry_msgs/Twist","topic":"/cmd_vel","qos":"reliable","data":{...}}
  {"op":"close"}

Events (stdout):
  {"event":"ready"}
  {"event":"ack","id":..,"op":..}
  {"event":"error","id":..,"error":..}
  {"event":"msg","id":..,"data":{"kind":"message","msg":{...}}}
  {"event":"msg","id":..,"data":{"kind":"image_jpeg","width":..,"height":..,
                                  "encoding":..,"frame_id":..,"stamp":{..},
                                  "image_b64":..}}
"""

from __future__ import annotations

import array
import base64
import importlib
import json
import sys
import threading
import traceback

import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rosidl_runtime_py.set_message import set_message_fields
from rosidl_runtime_py.utilities import get_message


def log(msg: str) -> None:
    print(f"[ros2_bridge] {msg}", file=sys.stderr, flush=True)


_write_lock = threading.Lock()


def emit(obj: dict) -> None:
    line = json.dumps(obj, separators=(",", ":"), allow_nan=True)
    with _write_lock:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def resolve_msg_type(name: str):
    """Accept 'pkg/Type', 'pkg/msg/Type' or 'pkg.msg.Type'."""
    parts = name.replace(".", "/").split("/")
    if len(parts) == 2:
        pkg, typ = parts
    elif len(parts) == 3 and parts[1] == "msg":
        pkg, _, typ = parts
    else:
        raise ValueError(f"unsupported msg_type {name!r}")
    return get_message(f"{pkg}/msg/{typ}"), f"{pkg}.msg", typ


def qos_from(spec) -> QoSProfile:
    if isinstance(spec, QoSProfile):
        return spec
    name = str(spec or "reliable").lower()
    if name == "best_effort":
        return QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=10,
        )
    if name == "latched":
        return QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
    if name.isdigit():
        return QoSProfile(depth=int(name))
    return QoSProfile(
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.VOLATILE,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )


def to_obj(v):
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, bytes):
        return {"__bytes__": base64.b64encode(v).decode("ascii")}
    if isinstance(v, (list, tuple, array.array)):
        return [to_obj(x) for x in v]
    if isinstance(v, dict):
        return {str(k): to_obj(x) for k, x in v.items()}
    if hasattr(v, "get_fields_and_field_types"):
        return {f: to_obj(getattr(v, f)) for f in v.get_fields_and_field_types()}
    return str(v)


def encode_image(msg, msg_cls_name: str) -> dict:
    import cv2
    import numpy as np

    enc = msg.encoding.lower()
    meta = {
        "width": int(msg.width),
        "height": int(msg.height),
        "encoding": msg.encoding,
        "frame_id": msg.header.frame_id,
        "stamp": {"sec": int(msg.header.stamp.sec), "nanosec": int(msg.header.stamp.nanosec)},
    }
    # Depth / metric images: send raw bytes losslessly (JPEG would corrupt values).
    if enc in ("32fc1", "16uc1", "mono16"):
        return {
            "kind": "depth_raw",
            **meta,
            "data_b64": base64.b64encode(bytes(msg.data)).decode("ascii"),
        }
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
    if enc == "rgb8":
        bgr = buf.reshape(msg.height, msg.width, 3)[:, :, ::-1]
    elif enc == "bgr8":
        bgr = buf.reshape(msg.height, msg.width, 3)
    elif enc == "rgba8":
        bgr = buf.reshape(msg.height, msg.width, 4)[:, :, 2::-1]
    elif enc == "bgra8":
        bgr = buf.reshape(msg.height, msg.width, 4)[:, :, :3]
    elif enc in ("mono8", "8uc1"):
        bgr = buf.reshape(msg.height, msg.width)
    else:
        raise ValueError(f"unsupported image encoding {msg.encoding!r}")
    ok, jpg = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        raise RuntimeError("jpeg encode failed")
    return {
        "kind": "image_jpeg",
        "width": int(msg.width),
        "height": int(msg.height),
        "encoding": msg.encoding,
        "frame_id": msg.header.frame_id,
        "stamp": {"sec": int(msg.header.stamp.sec), "nanosec": int(msg.header.stamp.nanosec)},
        "image_b64": base64.b64encode(jpg.tobytes()).decode("ascii"),
    }


class Bridge:
    def __init__(self) -> None:
        if not rclpy.ok():
            rclpy.init(args=None)
        self.node = rclpy.create_node("robonix_lerobot_ros2_bridge")
        self.executor = MultiThreadedExecutor()
        self.executor.add_node(self.node)
        self._spin_thread = threading.Thread(
            target=self._spin, name="bridge-spin", daemon=True
        )
        self._running = True
        self._spin_thread.start()
        self._subs: dict[str, tuple[object, str]] = {}
        self._pubs: dict[str, tuple[object, object, str]] = {}  # id -> (pub, msg_cls, type name)
        # Latest-only coalescing queue: high-rate streams (camera/depth/IMU/odom)
        # must not build up a backlog in the stdout pipe; each subscription keeps
        # only its newest message until the writer thread can ship it.
        self._pending: dict[str, tuple[object, str]] = {}
        self._pending_cond = threading.Condition()
        self._writer_thread = threading.Thread(
            target=self._writer_loop, name="bridge-writer", daemon=True
        )
        self._writer_thread.start()

    def _writer_loop(self) -> None:
        while self._running:
            with self._pending_cond:
                while self._running and not self._pending:
                    self._pending_cond.wait(timeout=0.05)
                if not self._running:
                    break
                batch = list(self._pending.items())
                self._pending.clear()
            for sub_id, (msg, typ) in batch:
                try:
                    if typ == "Image":
                        data = encode_image(msg, typ)
                    else:
                        data = {"kind": "message", "msg": to_obj(msg)}
                except Exception as exc:  # noqa: BLE001
                    emit({"event": "error", "id": sub_id, "error": f"encode: {exc!r}"})
                    continue
                emit({"event": "msg", "id": sub_id, "data": data})

    def _spin(self) -> None:
        while self._running and rclpy.ok():
            try:
                self.executor.spin_once(timeout_sec=0.05)
            except Exception as exc:  # noqa: BLE001
                if not self._running:
                    break
                log(f"spin error: {exc!r}")
                return

    def close(self) -> None:
        self._running = False
        with self._pending_cond:
            self._pending_cond.notify_all()
        try:
            self._writer_thread.join(timeout=1.0)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.executor.shutdown()
        except Exception:  # noqa: BLE001
            pass
        try:
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        if rclpy.ok():
            rclpy.shutdown()

    # -- ops ---------------------------------------------------------------

    def op_sub(self, req: dict) -> None:
        sub_id = req["id"]
        msg_type = req.get("msg_type", "std_msgs/Empty")
        topic = req["topic"]
        msg_cls, _mod, typ = resolve_msg_type(msg_type)
        is_image = typ == "Image"

        def callback(msg) -> None:
            with self._pending_cond:
                self._pending[sub_id] = (msg, typ)
                self._pending_cond.notify()

        sub = self.node.create_subscription(msg_cls, topic, callback, qos_from(req.get("qos")))
        self._subs[sub_id] = (sub, topic)

    def op_unsub(self, req: dict) -> None:
        sub_id = req["id"]
        with self._pending_cond:
            self._pending.pop(sub_id, None)
        entry = self._subs.pop(sub_id, None)
        if entry is not None:
            try:
                self.node.destroy_subscription(entry[0])
            except Exception:  # noqa: BLE001
                pass

    def op_pub(self, req: dict) -> None:
        pub_id = req["id"]
        msg_type = req["msg_type"]
        topic = req.get("topic")
        entry = self._pubs.get(pub_id)
        if entry is None or (topic and entry[2] != topic) or entry[1] is None:
            msg_cls, _mod, _typ = resolve_msg_type(msg_type)
            if not topic:
                raise ValueError("first pub for an id needs a topic")
            pub = self.node.create_publisher(msg_cls, topic, qos_from(req.get("qos")))
            entry = (pub, msg_cls, topic)
            self._pubs[pub_id] = entry
        pub, msg_cls, _topic = entry
        msg = msg_cls()
        set_message_fields(msg, req.get("data") or {})
        pub.publish(msg)

    def handle(self, req: dict) -> None:
        op = req.get("op")
        if op == "sub":
            self.op_sub(req)
        elif op == "unsub":
            self.op_unsub(req)
        elif op == "pub":
            self.op_pub(req)
        elif op == "close":
            emit({"event": "ack", "id": req.get("id"), "op": "close"})
            self.close()
            sys.exit(0)
        else:
            raise ValueError(f"unknown op {op!r}")
        emit({"event": "ack", "id": req.get("id"), "op": op})


def main() -> None:
    bridge = Bridge()
    emit({"event": "ready"})
    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = None
            try:
                req = json.loads(line)
                bridge.handle(req)
            except Exception as exc:  # noqa: BLE001
                log(traceback.format_exc())
                emit({"event": "error", "id": req.get("id") if isinstance(req, dict) else None, "error": repr(exc)})
    finally:
        bridge.close()


if __name__ == "__main__":
    main()
