"""Archive regression tests using synthetic inputs only."""
import unittest
import numpy as np
from scipy.spatial.transform import Rotation
import artifact as gs


class GeometryTest(unittest.TestCase):
    def setUp(self):
        fields = "x y z scale_0 scale_1 scale_2 rot_0 rot_1 rot_2 rot_3 opacity"
        self.rows = np.zeros(3, dtype=[(n, 'f4') for n in fields.split()])
        self.rows['rot_0'] = 1
        for j, val in enumerate([.45, .13, .07]):
            self.rows[f'scale_{j}'] = np.log(val)

    def test_decode(self):
        _, scales, rot, alpha = gs.get_geometry(self.rows)
        np.testing.assert_allclose(scales[0], [.45, .13, .07], rtol=1e-6)
        np.testing.assert_allclose(rot[0], gs.FRAME.T)
        np.testing.assert_allclose(alpha, .5)

    def test_selected_covariances(self):
        _, scales, rot, _ = gs.get_geometry(self.rows)
        cov, axes, quat = gs.shrink_selected(
            scales, rot, np.arange(3), np.eye(5, dtype=bool)[:3], np.eye(3),
            np.ones(3), np.ones(3), np.zeros(3), np.array([False, False, True]))
        self.assertTrue((np.linalg.eigvalsh(cov) > 0).all())
        self.assertTrue((axes.prod(axis=1) < scales.prod(axis=1)).all())
        np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.)
        r = gs.FRAME.T @ Rotation.from_quat(quat).as_matrix()
        np.testing.assert_allclose((r * axes[:, None, :]**2) @ r.swapaxes(1, 2),
                                   cov, atol=1e-10)


if __name__ == '__main__':
    unittest.main()
