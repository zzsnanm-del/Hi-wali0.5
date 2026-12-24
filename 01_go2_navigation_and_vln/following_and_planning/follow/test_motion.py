"""Offline unit tests for motion gate control law and safety rules."""
import math
import unittest

from motion import MAX_VX, MAX_VY, MAX_WZ, compute_command


class MotionTests(unittest.TestCase):
    def test_disabled_always_zero(self):
        out = compute_command(False, True, (0.4, 0.1, 0.2), 0.05, None, True, (0, 0, 0.3, 0), (2, 0))
        self.assertEqual(out, (0.0, 0.0, 0.0, 'off', False))

    def test_not_standing_triggers_auto_disarm(self):
        out = compute_command(True, False, (0.4, 0.0, 0.0), 0.05, None, True, (0, 0, 0.07, 0), (2, 0))
        self.assertEqual(out, (0.0, 0.0, 0.0, 'not_standing', True))

    def test_clamps_scan_velocity_limits(self):
        vx, vy, wz, mode, disarm = compute_command(
            True, True, (0.75, -0.35, 1.0), 0.05, None, True, (0, 0, 0.3, 0), (2, 0)
        )
        self.assertFalse(disarm)
        self.assertEqual(mode, 'following')
        self.assertAlmostEqual(vx, MAX_VX)
        self.assertAlmostEqual(vy, -MAX_VY)
        self.assertAlmostEqual(wz, MAX_WZ)

    def test_near_zone_stops_translation_and_turns_toward_person(self):
        # Person at 45 deg left within 0.75m near zone -> vx=0, vy=0, wz > 0
        vx, vy, wz, mode, disarm = compute_command(
            True, True, (0.4, 0.1, 0.0), 0.05, 'near', True, (0, 0, 0.3, 0.0), (0.5, 0.5)
        )
        self.assertFalse(disarm)
        self.assertEqual(mode, 'turning')
        self.assertEqual((vx, vy), (0.0, 0.0))
        self.assertGreater(wz, 0.3)

        # Person centered within 5 deg -> complete stop
        vx2, vy2, wz2, mode2, _ = compute_command(
            True, True, (0.4, 0.0, 0.0), 0.05, 'near', True, (0, 0, 0.3, 0.0), (0.7, 0.03)
        )
        self.assertEqual((vx2, vy2, wz2, mode2), (0.0, 0.0, 0.0, 'near'))

    def test_stale_scan_cmd_ignored(self):
        vx, vy, wz, mode, _ = compute_command(
            True, True, (0.4, 0.1, 0.2), 0.50, None, False, (0, 0, 0.3, 0.0), (2.0, 0.0)
        )
        self.assertEqual((vx, vy, wz, mode), (0.0, 0.0, 0.0, 'standby'))


if __name__ == '__main__':
    unittest.main()
