import unittest
import numpy as np
from go2_lightnav.contract import decode_prediction


class Bundle:
    def decode_waypoints(self, codes):
        return np.tile([.1, .02, .03], (10, 1))
    def is_stop(self, codes):
        return codes[0] == 6


class TokenContract(unittest.TestCase):
    def test_lost_target_does_not_authorize_motion(self):
        p = decode_prediction('<opos_0><act_l0_120><act_l1_248><act_l2_192>', Bundle(), 640, 480)
        self.assertFalse(p['visible'])
        self.assertTrue(p['stop_required_by_visibility'])
        self.assertFalse(p['motion_enabled'])

    def test_explicit_stop_zeros_residual_noise(self):
        p = decode_prediction('<opos_1><act_l0_6><act_l1_122><act_l2_174>', Bundle(), 640, 480)
        self.assertTrue(p['stop'])
        self.assertTrue(np.allclose(p['waypoints'], 0))

    def test_bad_token_order_or_range_rejected(self):
        for text in ['<act_l1_0><act_l0_0><act_l2_0>', '<act_l0_256><act_l1_0><act_l2_0>']:
            with self.assertRaises(ValueError):
                decode_prediction(text, Bundle(), 640, 480)

    def test_pointing_coordinate_is_frame_relative(self):
        p = decode_prediction('<opos_1><act_l0_1><act_l1_2><act_l2_3>', Bundle(), 960, 540)
        self.assertEqual(p['pointing']['opos_px'], [10., 10.])
        self.assertTrue(p['pointing']['opos_clamped'])


if __name__ == '__main__':
    unittest.main()
