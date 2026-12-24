"""Safe stdlib-only offline validation tests for Module 05 config templates and SmolVLA metrics.

Does NOT connect to any robot, camera, CAN bus, or network endpoint.
"""
import ipaddress
import json
import math
import unittest
from pathlib import Path

MOD05 = Path(__file__).resolve().parent.parent


def matmul(a, b):
    return [
        [sum(a[i][k] * b[k][j] for k in range(len(b))) for j in range(len(b[0]))]
        for i in range(len(a))
    ]


class Module05OfflineSchemaTests(unittest.TestCase):
    def test_handeye_calibration_template_is_valid_se3(self):
        p = MOD05 / "nero_visual_grasp" / "nero_pick" / "handeye_calibration.example.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertTrue(data.get("example_only"))
        self.assertFalse(data.get("hardware_verified"))
        T = data["final_refit_all_55_poses"]["T_base_ext"]
        self.assertEqual(len(T), 4)
        self.assertTrue(all(len(row) == 4 for row in T))
        self.assertEqual(T[3], [0.0, 0.0, 0.0, 1.0])
        R = [row[:3] for row in T[:3]]
        Rt = [[R[j][i] for j in range(3)] for i in range(3)]
        prod = matmul(Rt, R)
        for i in range(3):
            for j in range(3):
                self.assertAlmostEqual(prod[i][j], 1.0 if i == j else 0.0, places=6)
        ext = data["intrinsics_verified"]["external"]
        self.assertEqual(len(ext["wh"]), 2)
        self.assertEqual(len(ext["K"]), 3)
        self.assertGreaterEqual(len(ext["dist"]), 5)

    def test_drop_pose_template_matches_nero_pick_loader(self):
        p = MOD05 / "nero_visual_grasp" / "nero_pick" / "drop_pose.example.json"
        data = json.loads(p.read_text(encoding="utf-8"))
        self.assertEqual(len(data["joint_q_rad"]), 7)
        self.assertEqual(len(data["home_q_rad"]), 7)
        self.assertEqual(len(data["flange_xyz_m"]), 3)
        self.assertEqual(len(data["flange_rpy_rad"]), 3)
        self.assertTrue(all(math.isfinite(x) for x in data["joint_q_rad"] + data["home_q_rad"]))
        self.assertGreaterEqual(data["approach_mm"], 0.0)
        self.assertGreater(data["release_mm"], 0.0)

    def test_door_net_template_uses_distinct_doc_ipv4(self):
        p = MOD05 / "go2_door_recognition" / "deepdoors2_dinov3_binary" / "live_validation" / "door_net.example.json"
        cfg = json.loads(p.read_text(encoding="utf-8"))
        for role in ("robot", "server"):
            hosts = [ipaddress.IPv4Address(cfg[route][role]) for route in ("campus", "tailscale")]
            self.assertEqual(len(set(hosts)), 2)
            for h in hosts:
                self.assertFalse(h.is_unspecified)
                self.assertFalse(h.is_multicast)
        self.assertGreater(cfg["retry_seconds"], 0)

    def test_door_landmarks_and_models_schemas(self):
        lm_p = MOD05 / "go2_door_recognition" / "d435i_roi" / "landmarks.example.json"
        lm = json.loads(lm_p.read_text(encoding="utf-8"))
        expected_groups = {
            "single/closed", "single/ajar", "single/open",
            "double/closed", "double/ajar", "double/open",
        }
        self.assertEqual(set(lm["groups"].keys()), expected_groups)
        for combo, entries in lm["groups"].items():
            self.assertGreaterEqual(len(entries), 1, combo)
            for first, second, bottom in entries:
                self.assertTrue(0 <= first < 256 and 0 <= second < 256 and 0 < bottom <= 144)

        m_p = MOD05 / "go2_door_recognition" / "deepdoors2_dinov3_binary" / "live_validation" / "models.json"
        models = json.loads(m_p.read_text(encoding="utf-8"))
        slugs = {m["slug"] for m in models}
        self.assertTrue({"d435i-full", "d435i-roi", "deepdoors2"}.issubset(slugs))

    def test_smolvla_metrics_and_shuffle_control_consistency(self):
        m = json.loads((MOD05 / "smolvla_offline_exp" / "metrics.json").read_text(encoding="utf-8"))
        c = json.loads((MOD05 / "smolvla_offline_exp" / "check.json").read_text(encoding="utf-8"))
        self.assertEqual(m["steps"], 80)
        self.assertEqual(m["reload_max_diff"], 0.0)
        self.assertEqual(c["fresh_process_diff"], 0.0)
        self.assertAlmostEqual(m["after"]["normalized_mae"], c["normal"]["normalized_mae"], places=9)
        self.assertLess(m["after"]["normalized_mae"], m["before"]["normalized_mae"])
        self.assertLess(m["hold_state"]["normalized_mae"], m["after"]["normalized_mae"])
        self.assertLess(abs(c["misaligned_images"]["normalized_mae"] - c["normal"]["normalized_mae"]), 0.005)


if __name__ == "__main__":
    unittest.main()
