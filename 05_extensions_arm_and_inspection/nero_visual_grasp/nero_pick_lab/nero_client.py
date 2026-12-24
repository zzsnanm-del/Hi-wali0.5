"""Python client for the running NERO lab. Use system Python with ROS 2 Jazzy."""
from concurrent.futures import Future
import json
import math
from threading import Event, Lock, Thread
import time
from uuid import uuid4

import rclpy
from rclpy.context import Context
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from std_srvs.srv import Trigger

from dds_transport import configure_local_rgbd

CONTROL = "/nero_lab/control"


class NeroTimeout(TimeoutError):
    """A connection or response timed out. A submitted motion is also cancelled."""

    def __init__(self, operation, request_id=None):
        self.operation = operation
        self.request_id = request_id
        super().__init__(f"NERO {operation} timed out" + (f" ({request_id})" if request_id else ""))


class NeroClient:
    """Blocking calls with correlated replies. stop() can be called from another thread."""

    def __init__(self):
        configure_local_rgbd()
        self._context = Context()
        rclpy.init(context=self._context, signal_handler_options=SignalHandlerOptions.NO)
        self._node = rclpy.create_node(f"nero_client_{uuid4().hex[:12]}", context=self._context)
        self._commands = self._node.create_publisher(String, f"{CONTROL}/command", 20)
        self._results = self._node.create_subscription(String, f"{CONTROL}/result", self._receive, 20)
        self._status = self._node.create_client(Trigger, f"{CONTROL}/status")
        self._lock = Lock()
        self._waiting = {}
        self._closed = False
        self._executor = SingleThreadedExecutor(context=self._context)
        self._executor.add_node(self._node)
        self._thread = Thread(target=self._spin, name="nero-client", daemon=True)
        self._thread.start()

    def _spin(self):
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _receive(self, msg):
        try:
            data = json.loads(msg.data)
            request_id = data["id"]
        except (ValueError, KeyError, TypeError):
            return
        if not isinstance(request_id, str):
            return
        with self._lock:
            waiter = self._waiting.pop(request_id, None)
        if waiter is not None:
            waiter.set_result(data)

    def _deadline(self, timeout):
        if not math.isfinite(timeout) or not 0 < timeout <= 300:
            raise ValueError("timeout must be in (0, 300] seconds")
        return time.monotonic() + timeout

    def _wait_connection(self, condition, deadline, op):
        while True:
            if self._closed:
                raise RuntimeError("NeroClient is closed")
            if condition():
                return
            if time.monotonic() >= deadline:
                raise NeroTimeout(op)
            time.sleep(.02)

    def _publish(self, task):
        self._commands.publish(String(data=json.dumps(task, allow_nan=False)))

    def _request(self, op, args, timeout):
        deadline = self._deadline(timeout)
        self._wait_connection(lambda: self._commands.get_subscription_count()
                              and self._results.get_publisher_count(), deadline, op)
        request_id = uuid4().hex
        waiter = Future()
        try:
            with self._lock:
                if self._closed:
                    raise RuntimeError("NeroClient is closed")
                self._waiting[request_id] = waiter
                self._publish(dict(id=request_id, op=op, args=args,
                                   timeout_s=max(.001, deadline - time.monotonic())))
            return waiter.result(timeout=max(0., deadline - time.monotonic()))
        except (TimeoutError, KeyboardInterrupt) as exc:
            if op not in {"stop", "reset_scene"} and not self._closed:
                self._publish({"id": uuid4().hex, "op": "cancel", "args": {"target_id": request_id}})
            if isinstance(exc, KeyboardInterrupt):
                raise
            raise NeroTimeout(op, request_id) from exc
        finally:
            with self._lock:
                self._waiting.pop(request_id, None)

    def home(self, *, timeout=60.):
        return self._request("home", {}, timeout)

    def move_pose(self, x, y, z, qx, qy, qz, qw, *, timeout=60.):
        """Move TCP to world XYZ in metres and an XYZW quaternion."""
        return self._request("move_pose", {"xyz": [float(v) for v in (x, y, z)],
                                            "quaternion_xyzw": [float(v) for v in (qx, qy, qz, qw)]}, timeout)

    def move_joints(self, angles, *, timeout=60.):
        """Move joints 1 to 7 to the given angles in radians."""
        return self._request("move_joints", {"angles": [float(q) for q in angles]}, timeout)

    def follow_trajectory(self, joint_names, points, *, timeout=90.):
        """Execute an externally planned timed trajectory."""
        return self._request(
            "follow_trajectory",
            {
                "joint_names": list(joint_names),
                "points": points,
            },
            timeout,
        )

    def set_gripper(self, width_m, *, color=None, timeout=10.):
        return self._request(
            "set_gripper",
            {"width_m": float(width_m), "color": color},
            timeout,
        )

    def open_gripper(self, *, timeout=10.):
        return self.set_gripper(0.072, timeout=timeout)

    def close_gripper(self, *, color=None, timeout=10.):
        return self.set_gripper(
            0.022, color=color, timeout=timeout
        )

    def pick(self, color, *, timeout=60.):
        return self._request("pick", {"color": color}, timeout)

    def status(self, *, timeout=5.):
        deadline = self._deadline(timeout)
        self._wait_connection(self._status.service_is_ready, deadline, "status")
        future = self._status.call_async(Trigger.Request())
        done = Event()
        future.add_done_callback(lambda _: done.set())
        if not done.wait(timeout=max(0., deadline - time.monotonic())):
            self._status.remove_pending_request(future)
            raise NeroTimeout("status")
        reply = future.result()
        if not reply.success:
            raise RuntimeError(reply.message)
        return json.loads(reply.message)

    def stop(self, *, timeout=5.):
        """Interrupt an active task and hold the arm, retaining the gripper command."""
        return self._request("stop", {}, timeout)

    def reset_scene(self, *, timeout=10.):
        """Restore the full scene while no other command is active."""
        return self._request("reset_scene", {}, timeout)

    def move_cube(self, color, x, y, *, timeout=10.):
        """Place an unheld simulation cube on the workbench in world coordinates."""
        return self._request("move_cube", {"color": color, "xy": [x, y]}, timeout)

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            for waiter in self._waiting.values():
                waiter.set_exception(RuntimeError("NeroClient is closed"))
            self._waiting.clear()
        self._executor.shutdown(timeout_sec=2.)
        self._thread.join(timeout=2.)
        self._node.destroy_node()
        self._context.try_shutdown()

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        self.close()
