"""Map isolation, legacy compatibility, and dense-fusion regression checks."""
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from map_catalog import create, catalog, resolve, write_json, display_objects, label_position
from observed_geometry import ObservedGeometry


class Management(unittest.TestCase):
    def test_independent_maps_and_legacy_read_only_discovery(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);legacy=root/'runs/old';(legacy/'map').mkdir(parents=True)
            (legacy/'map/layout.pcd').write_bytes(b'old layout')
            write_json(legacy/'map-session.json',dict(frames=12,objects=3))
            original={p.name:p.read_bytes() for p in legacy.rglob('*') if p.is_file()}
            a=create(root,'地图 A');b=create(root,'地图 B')
            self.assertNotEqual(a,b);self.assertFalse((b/'map').exists())
            self.assertEqual(resolve(root,'old'),legacy)
            with self.assertRaises(ValueError):resolve(root,b.name)
            with self.assertRaises(ValueError):resolve(root,'../runs/old')
            self.assertEqual(len(catalog(root)),3)
            self.assertEqual(original,{p.name:p.read_bytes() for p in legacy.rglob('*') if p.is_file()})

    def test_scene_switch_hides_and_rejects_other_scene_maps(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            old=create(root,'Replica map')
            legacy=root/'runs/old';(legacy/'map').mkdir(parents=True)
            write_json(legacy/'map-session.json',dict(frames=12,objects=3))
            (legacy/'map/layout.pcd').write_bytes(b'layout')
            with patch('map_catalog.SCENE','room706_v1'):
                new=create(root,'706 map')
                self.assertEqual([x['id'] for x in catalog(root)],[new.name])
                self.assertEqual(resolve(root,new.name,saved_only=False),new)
                with self.assertRaises(ValueError):resolve(root,old.name,saved_only=False)
                with self.assertRaises(ValueError):resolve(root,'old')
            self.assertTrue(old.exists());self.assertTrue(legacy.exists())

    def test_fusion_is_bounded_repeatable_and_round_trips(self):
        rgb=np.full((80,120,3),120,np.uint8);depth=np.ones((80,120),np.float32)
        k=np.array([[60,0,59.5],[0,60,39.5],[0,0,1.]])
        pose=np.eye(4)
        fine=ObservedGeometry();coarse=ObservedGeometry(voxel=.045,stride=4)
        for geometry in (fine,coarse):geometry.add(rgb,depth,pose,k)
        self.assertGreater(len(fine.points),len(coarse.points))
        count=len(fine.points);fine.add(rgb,depth,pose,k)
        self.assertEqual(count,len(fine.points))
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'geometry.npz';fine.save(path);loaded=ObservedGeometry();loaded.load(path)
            np.testing.assert_array_equal(fine.points,loaded.points)
            loaded.add(rgb,depth,pose,k);self.assertEqual(count,len(loaded.points))
        limited=ObservedGeometry(limit=100);limited.add(rgb,depth,pose,k)
        self.assertEqual(len(limited.points),100)

    def test_viewers_share_labels_and_use_top_of_box(self):
        records=[dict(uid='a',label='chair',layer='global',bounds=[[0,0,0],[1,1,2]]),
                 dict(uid='b',label='unknown'),dict(uid='c',label='chair',layer='local',observations=2)]
        self.assertEqual([x['uid'] for x in display_objects(records)],['a'])
        self.assertEqual(label_position(records[0]),(.5,.5,2.1))

if __name__=='__main__':unittest.main(verbosity=2)
