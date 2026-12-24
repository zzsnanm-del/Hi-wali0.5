"""Tuning must be bounded, persistent, and unable to erase navigation geometry."""
import copy
import tempfile
import unittest
from pathlib import Path

import numpy as np
from map_settings import DEFAULTS, validate_patch, load_settings, save_settings, preview_cloud
from observed_geometry import ObservedGeometry


class Tuning(unittest.TestCase):
    def test_rejects_nonfinite_unknown_and_inconsistent_settings(self):
        patches = [dict(display=dict(point_size=float('nan'))),
                   dict(display=dict(point_size=float('inf'))),
                   dict(display=dict(labels=1)), dict(mapping=dict(stride=1.5)),
                   dict(mapping=dict(limit=3000000)), dict(display=dict(min_height=3,max_height=2)),
                   dict(display=dict(point_shape='triangle')), dict(display=dict(unknown=True)),
                   dict(unknown={}), []]
        for patch in patches:
            with self.subTest(patch=patch), self.assertRaises(ValueError):validate_patch(DEFAULTS,patch)

    def test_partial_updates_preserve_other_values_and_defaults(self):
        before=copy.deepcopy(DEFAULTS)
        result=validate_patch(DEFAULTS,dict(display=dict(point_size=.04)))
        self.assertEqual(result['mapping'],DEFAULTS['mapping'])
        self.assertEqual(result['display']['point_size'],.04)
        self.assertEqual(DEFAULTS,before)

    def test_settings_survive_restart_and_bad_files_fall_back(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'settings.json'
            expected=validate_patch(DEFAULTS,dict(mapping=dict(voxel=.01,stride=1,limit=1200000)))
            save_settings(path,expected);self.assertEqual(load_settings(path),expected)
            path.write_text('{broken');self.assertEqual(load_settings(path),DEFAULTS)

    def test_visual_clipping_and_budget_leave_source_geometry_unchanged(self):
        points=np.c_[np.arange(80000),np.zeros(80000),np.linspace(-1,4,80000)]
        colors=np.full((80000,3),100,np.uint8);original=points.copy()
        display=validate_patch(DEFAULTS,dict(display=dict(min_height=0,max_height=2,max_points=20000)))['display']
        shown,rgb=preview_cloud(points,colors,display)
        self.assertEqual(len(shown),20000);self.assertTrue(np.all((shown[:,2]>=0)&(shown[:,2]<=2)))
        shown[:]=0;rgb[:]=0
        np.testing.assert_array_equal(points,original);self.assertTrue(np.all(colors==100))
        display['min_height']=3.;display['max_height']=3.1
        self.assertGreater(len(preview_cloud(points,colors,display)[0]),0)

    def test_empty_height_slice_is_valid(self):
        display=copy.deepcopy(DEFAULTS['display']);display['min_height']=1.
        points=np.zeros((4,3));colors=np.zeros((4,3),np.uint8)
        self.assertEqual(preview_cloud(points,colors,display)[0].shape,(0,3))

    def test_saved_map_retains_its_own_voxel_stride_and_limit(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'geometry.npz'
            original=ObservedGeometry(voxel=.01,stride=1,limit=1200000);original.save(path)
            restored=ObservedGeometry(voxel=.045,stride=4,limit=300000);restored.load(path)
            self.assertEqual((restored.voxel,restored.stride,restored.limit),(.01,1,1200000))


if __name__=='__main__':unittest.main(verbosity=2)
