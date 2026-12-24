"""Offline checks. No camera, ROS or model required."""
import unittest

import numpy as np

from footprint import Footprint, sample_torso_depth


class GoalTests(unittest.TestCase):
    def setUp(self):
        self.f = Footprint()

    def track(self, t, x, token=1, epoch=0):
        return self.f.update('TRACKING', t, (x, 0), epoch, token)

    def test_static_timestamp(self):
        self.track(0, 2)
        for i in range(1, 101):
            goal = self.track(i / 10, 2 + .02 * (-1)**i)
        self.assertEqual(goal, (10, 2, 0))
        self.assertTrue(self.f.live)

    def test_moving_timestamp(self):
        for i in range(11):
            t = i / 10
            self.assertEqual(self.track(t, t), (t, t, 0))

    def test_invalid_freezes(self):
        first = self.track(1, 2)
        for t, x in [(1.1, 5), (1, 2), (.9, 2), (1.2, np.nan), (np.inf, 2)]:
            self.assertEqual(self.track(t, x), first)
            self.assertFalse(self.f.live)
        self.assertEqual(self.track(1.3, 2.1), (1.3, 2.1, 0))
        self.assertTrue(self.f.live)

    def test_depth_gap(self):
        for i in range(3):
            self.track(i / 10, 2)
        self.assertEqual(self.f.update('TRACKING', .3, None), (.2, 2, 0))
        self.assertFalse(self.f.live)
        self.assertEqual(self.track(1, 3.6), (1, 3.6, 0))

    def test_identity_and_epoch(self):
        first = self.track(1, 2)
        for state in ('LOST', 'REACQUIRING'):
            self.assertEqual(self.f.update(state), first)
            self.assertFalse(self.f.live)
        self.assertEqual(self.track(3, 4), (3, 4, 0))
        self.assertEqual(self.track(3.1, 1, token=2), (3.1, 1, 0))
        self.assertIsNone(self.f.update('LOST', odom_epoch=1))
        self.track(4, 2, epoch=1)
        self.assertIsNone(self.f.update('IDLE'))

    def test_torso(self):
        k = np.zeros((17, 3))
        k[[5, 6, 11, 12]] = [(260,160,1), (380,160,1), (280,260,1), (360,260,1)]
        person = dict(box=[200,50,440,450], pose=k, conf=.95)
        z = np.full((480, 640), 5100, np.uint16)
        z[220:241, 310:331] = 2100
        def sample():
            return sample_torso_depth(person, z, .001)
        self.assertAlmostEqual(sample()[2], 2.1, places=3)
        z[230, 320] = 500
        z[::4, :] = 0
        self.assertAlmostEqual(sample()[2], 2.1, places=3)
        z[220:241, 310:331] = 0
        self.assertIsNone(sample())
        z.fill(0)
        self.assertIsNone(sample())


if __name__ == '__main__':
    unittest.main()
