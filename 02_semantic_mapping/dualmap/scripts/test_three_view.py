import unittest
import tempfile
from pathlib import Path
import numpy as np
from observed_geometry import ObservedGeometry
from execution_planner import plan_observed
from semantic_query import normalize_query
from instance_visualization import InstanceRegistry, render_instances


class Workflow(unittest.TestCase):
    def test_freespace_clearing_requires_repeated_observation(self):
        g=ObservedGeometry(voxel=.02,stride=1)
        rgb=np.full((40,60,3),100,np.uint8);pose=np.eye(4)
        k=np.array([[30,0,29.5],[0,30,19.5],[0,0,1.]])
        g.add(rgb,np.ones((40,60),np.float32),pose,k)
        g.add(rgb,np.full((40,60),2.,np.float32),pose,k)
        self.assertTrue(np.any(np.isclose(g.points[:,2],1.)))
        g.add(rgb,np.full((40,60),2.,np.float32),pose,k)
        self.assertFalse(np.any(np.isclose(g.points[:,2],1.)))
        self.assertGreater(g.removed_points,0)

    def test_occluded_out_of_view_and_invalid_depth_do_not_erase_old_surfaces(self):
        rgb=np.full((20,30,3),100,np.uint8);pose=np.eye(4)
        k=np.array([[15,0,14.5],[0,15,9.5],[0,0,1.]])
        for scenario in ('occluded','out_of_view','invalid'):
            g=ObservedGeometry(voxel=.02,stride=1);g.add(rgb,np.ones((20,30),np.float32),pose,k)
            new_pose=pose.copy();depth=np.ones((20,30),np.float32)
            if scenario=='occluded':depth[:]=.5
            if scenario=='out_of_view':new_pose[0,3]=10
            if scenario=='invalid':depth[:]=np.nan
            for _ in range(3):g.add(rgb,depth,new_pose,k)
            self.assertTrue(np.any(np.isclose(g.points[:,2],1.)),scenario)
            self.assertEqual(g.removed_points,0,scenario)

    def test_same_class_masks_have_persistent_distinct_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'ids.json';registry=InstanceRegistry(path)
            rgb=np.full((60,100,3),90,np.uint8)
            a=np.zeros((60,100),bool);a[25:55,5:35]=True
            b=np.zeros_like(a);b[25:55,65:95]=True
            entries=[dict(uid=uid,label='chair',mask=mask,xyxy=box,confidence=.9)
                     for uid,mask,box in [('chair-left',a,[5,25,35,55]),('chair-right',b,[65,25,95,55])]]
            image,records=render_instances(rgb,entries,registry)
            self.assertNotEqual(records[0]['instance_id'],records[1]['instance_id'])
            self.assertFalse(np.array_equal(image[40,20],image[40,80]))
            self.assertTrue(np.array_equal(image[59,50],rgb[59,50]))
            registry.save();restored=InstanceRegistry(path)
            _,again=render_instances(rgb,entries[::-1],restored)
            self.assertEqual(again[1]['instance_id'],records[0]['instance_id'])
            self.assertEqual(again[1]['color'],records[0]['color'])

    def test_restored_geometry_keeps_old_surfaces_when_extended(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'geometry.npz';g=ObservedGeometry()
            depth=np.full((16,16),2.,np.float32);rgb=np.full((16,16,3),100,np.uint8)
            k=np.array([[16,0,7.5],[0,16,7.5],[0,0,1.]])
            g.add(rgb,depth,np.eye(4),k);g.save(path)
            restored=ObservedGeometry();restored.load(path)
            old=restored.points.copy();pose=np.eye(4);pose[0,3]=2
            restored.add(rgb,depth,pose,k)
            self.assertEqual(restored.frames,2)
            self.assertGreater(len(restored.points),len(old))
            for point in old:self.assertTrue(np.any(np.all(restored.points==point,axis=1)))

    def test_no_geometry_before_observation(self):
        geometry=ObservedGeometry();self.assertEqual(len(geometry.points),0)
        depth=np.full((16,16),2.,np.float32);rgb=np.full((16,16,3),100,np.uint8)
        k=np.array([[16,0,7.5],[0,16,7.5],[0,0,1.]])
        geometry.add(rgb,depth,np.eye(4),k)
        self.assertTrue(len(geometry.points)>0)
        self.assertTrue(np.allclose(geometry.points[:,2],2.))
        first=len(geometry.points);geometry.add(rgb,depth,np.eye(4),k)
        self.assertEqual(len(geometry.points),first)

    def test_execution_uses_observed_floor(self):
        x,y=np.mgrid[0:4:.05,-1:1:.05]
        points=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        path,meta=plan_observed(points,[.3,0],[[3.,-.2,0],[3.5,.2,1]])
        self.assertTrue(len(path)>2);self.assertLess(path[-1,0],2.6)
        self.assertGreater(meta['target_standoff_m'],.52)

    def test_wall_blocks_execution(self):
        x,y=np.mgrid[0:4:.05,-1:1:.05]
        floor=np.c_[x.ravel(),y.ravel(),np.zeros(x.size)]
        wall=np.c_[np.full(80,1.5),np.linspace(-1,1,80),np.full(80,.5)]
        with self.assertRaises(ValueError):plan_observed(np.r_[floor,wall],[.3,0],[[3.,-.2,0],[3.5,.2,1]])

    def test_chinese_and_english_queries(self):
        self.assertEqual(normalize_query('请去红色椅子旁'),'red chair')
        self.assertEqual(normalize_query('去可以坐的地方'),'a place to sit')
        self.assertEqual(normalize_query('a blue sofa'),'a blue sofa')
        with self.assertRaises(ValueError):normalize_query('把东西收拾好')

if __name__=='__main__':unittest.main(verbosity=2)
