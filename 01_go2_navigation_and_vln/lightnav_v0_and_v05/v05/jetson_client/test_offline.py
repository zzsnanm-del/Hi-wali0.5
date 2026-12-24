"""Safe offline stdlib unit tests for Jetson LightNav-0.5 client logic.

Covers SE(2) motion compensation, StateBuffer bounded interpolation/clock-rollback,
submit_mpc state routing, MotorBridge dry-run mode, and WebSocket protocol validation.
Does NOT require ROS 2, RealSense, websockets, numpy, or any live hardware.
"""
import json
import math
import unittest
from types import SimpleNamespace

from adapter import MotorBridge
from client import request
from main import submit_mpc
from state import Imu, MS, Odom, StateBuffer
from transform import compensate, compose, relative, wrap


class FakeWebSocket:
    def __init__(self, reply_obj):
        self.sent = []
        self._reply = json.dumps(reply_obj)

    def send(self, text):
        self.sent.append(json.loads(text))

    def recv(self, timeout=None):
        return self._reply


class JetsonClientOfflineTests(unittest.TestCase):
    def test_se2_compensation_matches_rotation_and_expiry(self):
        points = [(i / 10.0, 0.0, 0.0) for i in range(1, 11)]
        ready = 235_000_000
        path = compensate(points, (0.0, 0.0, 0.0), (0.2, 0.0, math.pi / 2), 0, ready)
        self.assertEqual(len(path), 8)
        self.assertEqual(path[0][0] - ready, 65_000_000)
        self.assertAlmostEqual(path[-1][1], 0.0, places=9)
        self.assertAlmostEqual(path[-1][2], -0.8, places=9)
        self.assertAlmostEqual(path[-1][3], -math.pi / 2, places=9)

    def test_se2_rejects_bad_timestamps_or_nan(self):
        with self.assertRaises(ValueError):
            compensate([(0.1, 0.0, 0.0)], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 100, 50)
        with self.assertRaises(ValueError):
            compensate([(float("nan"), 0.0, 0.0)], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 0, 0)
        # Inverse consistency: relative(a, compose(a, b)) == b
        a = (1.2, -0.5, 0.7)
        b = (0.3, 0.4, -0.2)
        recovered = relative(a, compose(a, b))
        for got, exp in zip(recovered, b):
            self.assertAlmostEqual(got, exp, places=9)
        self.assertAlmostEqual(wrap(3 * math.pi), math.pi, places=9)

    def test_state_buffer_interpolation_and_gap_guard(self):
        buf = StateBuffer()
        buf.odom.append(Odom(100 * MS, 100 * MS, (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))
        buf.odom.append(Odom(140 * MS, 140 * MS, (0.4, 0.0, 0.4), (0.0, 0.0, 0.0)))
        buf.imu.append(Imu(120 * MS, 120 * MS, (0.0, 0.0, 0.2), (0.0, 0.0, 0.0), (0.0, 0.0, 9.8), 0))
        sample = buf.at(120 * MS)
        self.assertIsNotNone(sample)
        pose, imu = sample
        self.assertAlmostEqual(pose[0], 0.2, places=6)
        self.assertAlmostEqual(pose[2], 0.2, places=6)
        self.assertEqual(imu.error_code, 0)
        # Extrapolation past newest sample must return None
        self.assertIsNone(buf.at(150 * MS))

    def test_submit_mpc_routes_wait_missing_and_valid(self):
        calls = []

        def update(seq, points, pose, capture_mono_ns):
            calls.append((seq, points, pose, capture_mono_ns))

        fake_buf = SimpleNamespace(at=lambda t: ((0.1, 0.2, 0.3), SimpleNamespace(error_code=0)))
        row_stop = {
            "seq": 1,
            "capture_mono_ns": 1000,
            "data": {"stop": True, "actions": {"actions": [[0.0, 0.0, 0.0]] * 10}},
        }
        res = submit_mpc(fake_buf, update, row_stop)
        self.assertEqual(res["reason"], "wait")
        self.assertIsNone(calls[-1][1])

        empty_buf = SimpleNamespace(at=lambda t: None)
        row_missing = {
            "seq": 2,
            "capture_mono_ns": 2000,
            "data": {"stop": False, "actions": {"actions": [[0.1, 0.0, 0.0]] * 10}},
        }
        res_m = submit_mpc(empty_buf, update, row_missing)
        self.assertEqual(res_m["reason"], "missing_state")
        self.assertEqual(calls[-1][1], [])

        res_ok = submit_mpc(fake_buf, update, row_missing)
        self.assertEqual(res_ok["reason"], "mpc")
        self.assertEqual(len(calls[-1][1]), 10)
        self.assertEqual(calls[-1][2], (0.1, 0.2, 0.3))

    def test_motor_bridge_dry_run_never_spawns_sdk(self):
        bridge = MotorBridge(dry_run=True)
        try:
            self.assertIsNone(bridge.proc)
            self.assertEqual(bridge.follow(0.25, -0.5), "Move(vx=0.250, vy=0.000, vyaw=-0.500)")
            self.assertEqual(bridge.stop(), "StopMove()")
        finally:
            bridge.close()

    def test_protocol_request_validates_action_rc_and_seq(self):
        ws_ok = FakeWebSocket({"action": "next", "data": {"rc": 0, "seq": 7}})
        body = request(ws_ok, "next", 5, seq=7)
        self.assertEqual(body["seq"], 7)

        ws_mismatch = FakeWebSocket({"action": "next", "data": {"rc": 0, "seq": 8}})
        with self.assertRaises(ValueError):
            request(ws_mismatch, "next", 5, seq=7)

        ws_err = FakeWebSocket({"action": "next", "data": {"rc": 1, "msg": "busy"}})
        with self.assertRaises(RuntimeError):
            request(ws_err, "next", 5, seq=7)


if __name__ == "__main__":
    unittest.main()
