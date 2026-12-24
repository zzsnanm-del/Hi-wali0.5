"""Offline checks for simplified 0.75m follow_goal."""
import unittest
import numpy as np
from follow_goal import FOLLOW, MAX_GAP, follow_goal

EMPTY = np.empty((0, 2))


class FollowTests(unittest.TestCase):
    def test_open_and_hysteresis(self):
        g, st = follow_goal((0, 0), (3, 0), EMPTY)
        self.assertEqual(st, 'ready')
        np.testing.assert_allclose(g, (3 - FOLLOW, 0))
        self.assertEqual(follow_goal((0, 0), (3.04, 0.02), EMPTY, g)[0], g)
        self.assertNotEqual(follow_goal((0, 0), (2.75, 0), EMPTY, g)[0], g)

    def test_near(self):
        for distance in (0.0, FOLLOW, FOLLOW + 0.09):
            self.assertEqual(follow_goal((0, 0), (distance, 0), EMPTY, (1.0, 0.0)), (None, 'near'))

    def test_shifts_off_inflated_obstacle(self):
        old = (3 - FOLLOW, 0.0)
        g, st = follow_goal((0, 0), (3, 0), np.array([[3 - FOLLOW, 0.0]]), old)
        self.assertEqual(st, 'ready')
        self.assertNotEqual(g, old)
        gap = np.linalg.norm(np.array(g) - np.array([3.0, 0.0]))
        self.assertTrue(FOLLOW - 1e-6 <= gap <= MAX_GAP + 1e-6)

    def test_far_target_clamped_into_sliding_map(self):
        g, st = follow_goal((0, 0), (7, 0), EMPTY)
        self.assertEqual(st, 'ready')
        self.assertAlmostEqual(g[0], 4.30, places=2)

    def test_negative_odom(self):
        g, st = follow_goal((-2, -2), (-2, -4), EMPTY)
        self.assertEqual(st, 'ready')
        np.testing.assert_allclose(g, (-2, -4 + FOLLOW))


if __name__ == '__main__':
    unittest.main()
