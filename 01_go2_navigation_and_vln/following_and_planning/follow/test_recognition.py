"""Offline tests for pose-guided dual cropping, multi-view gallery and 3D spatial continuity."""
import unittest
import numpy as np

from recognition import Identity, crop_pair, similarity


def make_feat(body_angle_deg, torso_angle_deg, full=True):
    b = np.zeros(512, dtype=np.float32)
    t = np.zeros(512, dtype=np.float32)
    rb, rt = np.deg2rad(body_angle_deg), np.deg2rad(torso_angle_deg)
    b[0], b[1] = np.cos(rb), np.sin(rb)
    t[0], t[1] = np.cos(rt), np.sin(rt)
    return np.concatenate([b, t, np.array([1.0 if full else 0.0], dtype=np.float32)])


class RecognitionTests(unittest.TestCase):
    def test_hand_raise_crop_trims_raised_arm(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        k = np.zeros((17, 3), dtype=float)
        k[0] = [320, 140, 0.9]   # nose at y=140
        k[5] = [295, 180, 0.9]   # left shoulder at y=180
        k[6] = [345, 180, 0.9]   # right shoulder at y=180
        k[9] = [285, 45, 0.9]    # raised left wrist way up at y=45!
        k[11] = [302, 290, 0.9]  # left hip
        k[12] = [338, 290, 0.9]  # right hip
        # Bounding box extended up to y=30 because of raised hand
        body, torso, full = crop_pair(img, (260, 30, 380, 440), k)
        # Trimmed body height should cut off raised arm above head (~y=114..440 -> ~326px, NOT 410px!)
        self.assertLess(body.shape[0], 350)
        self.assertGreaterEqual(body.shape[0], 290)
        self.assertTrue(full)
        # Torso crop should tightly cover shoulders-to-hips (~136px tall)
        self.assertTrue(100 <= torso.shape[0] <= 170)

    def test_close_range_half_body_truncation_uses_torso(self):
        # Reference at 2.2m (full body): body=0 deg, torso=0 deg
        ref = make_feat(0.0, 0.0, full=True)
        # Close-up at 0.80m (legs cut off at bottom -> body feature corrupted to 75 deg, torso stays ~15 deg!)
        close_up = make_feat(75.0, 15.0, full=False)
        score = similarity(ref[None, :], close_up)
        # Pure body cosine is cos(75 deg)=0.259, but torso-shifted similarity must stay > 0.90!
        self.assertGreater(score, 0.90)

    def test_neutral_anchor_and_front_to_back_turn(self):
        ident = Identity()
        f_hand = make_feat(0, 0)
        # Register via hand-raise
        ident.update({1: f_hand}, {1}, select=1, raised_ids={1}, positions={1: (2.0, 0.0)}, stamp=1.0)
        anchor_ref = ident.anchor
        self.assertTrue(ident.need_neutral)
        self.assertIsNone(ident.neutral)

        # Lower hand -> permanently captures neutral anchor WITHOUT mutating self.anchor identity!
        f_neutral = make_feat(18, 15)
        ident.update({1: f_neutral}, {1}, raised_ids=set(), positions={1: (2.02, 0.0)}, stamp=1.1)
        self.assertIs(ident.anchor, anchor_ref)
        self.assertIsNotNone(ident.neutral)

        # Stationary frames (high similarity > 0.90) must NOT bloat self.recent
        for step in range(10):
            ident.update({1: make_feat(20, 16)}, {1}, positions={1: (2.03, 0.0)}, stamp=1.2 + step * 0.1)
        self.assertEqual(len(ident.recent), 0)

        # Gradual turn from front (20 deg) -> side (55 deg) -> back (95 deg) -> 130 deg keeps TRACKING continuously!
        for idx, ang in enumerate((50, 85, 118, 148)):
            ident.update({1: make_feat(ang, ang - 5)}, {1}, positions={1: (2.05 + idx * 0.05, 0.0)}, stamp=2.5 + idx * 0.1)
            self.assertEqual(ident.state, 'TRACKING')
        self.assertGreaterEqual(len(ident.recent), 2)

    def test_id_switch_requires_two_clean_observations(self):
        ident = Identity()
        ident.update({3: make_feat(0, 0)}, {3}, select=3, positions={3: (2.0, 1.0)}, stamp=10.0)
        self.assertEqual(ident.track, 3)

        # BoT-SORT switches ID #3 -> #7 during a turn (appearance drops to ~0.59 < old 0.72 threshold!),
        # but 3D odom_lio confirms #7 is isolated right at (2.08, 1.03)!
        f_turned = make_feat(54, 52)  # cos(53 deg) ~= 0.60
        ident.update({7: f_turned}, {7}, positions={7: (2.08, 1.03)}, stamp=10.15)
        self.assertEqual(ident.state, 'REACQUIRING')
        self.assertIsNone(ident.track)
        ident.update({7: f_turned}, {7}, positions={7: (2.09, 1.04)}, stamp=10.30)
        self.assertEqual(ident.state, 'TRACKING')
        self.assertEqual(ident.track, 7)

    def test_locked_shortlist_and_recovery(self):
        i = Identity()
        self.assertEqual(i.candidates([1, 2], {1, 2}, None), [])
        i.update({1: make_feat(0, 0)}, {1}, select=1)
        self.assertEqual(i.candidates([1, 2], {1, 2}, None), [1])
        self.assertEqual(i.candidates([1, 2], {1, 2}, 2), [2])
        i.update({}, set())
        self.assertEqual(i.candidates([1, 2], {1, 2}, None), [1, 2])

    def test_excluded_candidate_cannot_block_recovery(self):
        i = Identity()
        i.update({1: make_feat(0, 0)}, {1}, select=1, positions={1:(0,0)}, stamp=1.)
        for t in (1.1, 1.2):
            i.update({2: make_feat(40,40), 3: make_feat(0,0)}, {2,3},
                     positions={2:(.1,0),3:(4,0)}, stamp=t)
        self.assertEqual(i.track, 2)

    def test_ambiguous_and_occluded_cannot_relock(self):
        i = Identity()
        f = make_feat(0, 0)
        i.update({1:f}, {1}, select=1, positions={1:(0,0)}, stamp=1.)
        for t in (1.1,1.2):
            i.update({2:f}, set(), positions={2:(.1,0)}, stamp=t)
            self.assertIsNone(i.track)
        for t in (1.3,1.4):
            i.update({2:f, 3:f}, {2,3}, positions={2:(.1,0),3:(.2,0)}, stamp=t)
            self.assertIsNone(i.track)
        i.update({2:f}, {2})
        i.update({}, set())
        i.update({2:f}, {2})
        self.assertIsNone(i.track)

    def test_3d_spatial_veto_blocks_distant_lookalike_impostor(self):
        ident = Identity()
        ident.update({1: make_feat(0, 0)}, {1}, select=1, positions={1: (1.5, 0.0)}, stamp=20.0)

        # 0.2s later, target #1 is occluded; an identical-dressed impostor #9 stands 2.6m away at (1.5, 2.6)
        ident.update({9: make_feat(5, 5)}, {9}, positions={9: (1.5, 2.6)}, stamp=20.2)
        self.assertEqual(ident.state, 'LOST')
        self.assertIsNone(ident.track)

        # After long occlusion (> 2.5s), spatial gate opens so real target re-entering at (3.5, 1.2) CAN be reacquired
        for k in range(2):
            ident.update({12: make_feat(12, 10)}, {12}, positions={12: (3.5, 1.2)}, stamp=23.5 + k * 0.1)
        self.assertEqual(ident.state, 'TRACKING')
        self.assertEqual(ident.track, 12)


if __name__ == '__main__':
    unittest.main()
