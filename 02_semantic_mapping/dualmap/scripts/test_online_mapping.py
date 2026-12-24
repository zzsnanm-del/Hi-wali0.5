"""Native object checkpoint and online state machine regression tests; no model inference."""
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import open3d as o3d
from hydra import compose,initialize_config_dir
from utils.object import LocalObject,GlobalObject,LocalObjStatus
from utils.types import LocalObservation
from utils.local_map_manager import LocalMapManager
from utils.global_map_manager import GlobalMapManager
from utils.visualizer import ReRunVisualizer
from dualmap_node import Mapper
from observed_geometry import ObservedGeometry
from instance_visualization import InstanceRegistry
from online_checkpoint import save_checkpoint,restore_runtime,checkpoint_directory
from map_catalog import catalog


class SnapshotTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.root=Path(self.temp.name)
        self.directory=self.root/'maps/map-test';self.directory.mkdir(parents=True)
        (self.directory/'map-info.json').write_text(json.dumps(dict(name='test')))
        with initialize_config_dir(config_dir='/workspace/DualMap/config',version_base=None):
            self.cfg=compose(config_name='runner_ros',overrides=[f'map_save_path={self.directory}/map','use_rerun=false','use_rviz=false'])
        self.cfg.yolo.given_classes_path='/workspace/DualMap/config/class_list/gpt_indoor_general.txt'
        ReRunVisualizer(self.cfg).set_use_rerun(False)
        self.core=self.make_core(self.cfg)
        cloud=o3d.geometry.PointCloud();cloud.points=o3d.utility.Vector3dVector([[0,0,.5],[.1,0,.5],[0,.1,.5],[.1,.1,.6]])
        cloud.colors=o3d.utility.Vector3dVector(np.full((4,3),.5))
        global_obj=GlobalObject();global_obj.class_id=0;global_obj.pcd=cloud;global_obj.pcd_2d=cloud
        global_obj.clip_ft=np.ones(512)/np.sqrt(512);global_obj.observed_num=7
        self.core.global_map_manager.global_map=[global_obj];self.core.global_map_manager.is_initialized=True
        local_obj=LocalObject();local_obj.class_id=0;local_obj.pcd=cloud;local_obj.bbox=cloud.get_axis_aligned_bounding_box()
        local_obj.clip_ft=global_obj.clip_ft.copy();local_obj.observed_num=4;local_obj.status=LocalObjStatus.PENDING
        observation=LocalObservation(idx=4,pcd=cloud,bbox=local_obj.bbox,mask=np.ones((2,2),bool))
        local_obj.observations=[observation];self.core.local_map_manager.local_map=[local_obj]
        self.core.local_map_manager.graph.add_node(local_obj.uid);self.core.local_map_manager.set_curr_idx(4)
        self.geometry=ObservedGeometry();self.geometry.points=np.array([[0,0,0]],np.float32)
        self.geometry.colors=np.full((1,3),100,np.uint8);self.geometry.weights=np.ones(1,np.float32)
        self.geometry.free_misses=np.zeros(1,np.uint8);self.geometry.frames=4
        self.geometry.save(self.directory/'geometry.npz')
        (self.directory/'instance-ids.json').write_text(json.dumps({str(local_obj.uid):9,str(global_obj.uid):1}))
        self.core.detector.layout_pointcloud=cloud

    def make_core(self,cfg):
        gm=GlobalMapManager(cfg);lm=LocalMapManager(cfg)
        detector=SimpleNamespace(layout_pointcloud=o3d.geometry.PointCloud())
        def save_layout():
            return o3d.io.write_point_cloud(str(Path(cfg.map_save_path)/'layout.pcd'),detector.layout_pointcloud)
        detector.save_layout=save_layout
        classes=gm.visualizer.obj_classes
        return SimpleNamespace(cfg=cfg,global_map_manager=gm,local_map_manager=lm,detector=detector,
            visualizer=SimpleNamespace(obj_classes=classes),keyframe_counter=4,curr_frame_id=4,
            map_lock=threading.RLock(),drain_updates=lambda:None)

    def tearDown(self):self.temp.cleanup()

    def save(self):return save_checkpoint(self.directory,self.core,4,dict(geometry_points=1,scene='replicacad_go2_apt1_v1'))

    def test_snapshot_restores_local_tracking_global_counts_and_graph(self):
        result=self.save();path=checkpoint_directory(self.directory)
        original=self.core.local_map_manager.local_map[0]
        restored=self.make_core(self.cfg);frames=restore_runtime(restored,path/'runtime-state.pkl')
        obj=restored.local_map_manager.local_map[0]
        self.assertEqual(frames,4);self.assertEqual(obj.uid,original.uid)
        self.assertEqual(obj.status,LocalObjStatus.PENDING);self.assertEqual(obj.observed_num,4)
        self.assertEqual(restored.global_map_manager.global_map[0].observed_num,7)
        self.assertTrue(obj.observations[0].mask.all());self.assertIn(obj.uid,restored.local_map_manager.graph)
        np.testing.assert_array_equal(obj.class_probs,original.class_probs)
        np.testing.assert_array_equal(np.asarray(obj.pcd.points),np.asarray(original.pcd.points))
        self.assertTrue((path/'map/layout.pcd').exists());self.assertTrue(catalog(self.root)[0]['saved'])
        self.assertEqual(result['local_objects'],1)

    def test_failed_snapshot_preserves_last_committed_version_and_legacy_files(self):
        (self.directory/'map').mkdir(exist_ok=True);(self.directory/'map/legacy').write_bytes(b'keep')
        first=self.save();before=(self.directory/'checkpoint.json').read_bytes()
        with patch.object(self.core.detector,'save_layout',side_effect=RuntimeError('disk error')):
            with self.assertRaises(RuntimeError):self.save()
        self.assertEqual((self.directory/'checkpoint.json').read_bytes(),before)
        self.assertEqual((self.directory/'map/legacy').read_bytes(),b'keep')
        self.assertEqual(checkpoint_directory(self.directory).name,first['version'])

    def test_saving_does_not_stop_scanning_or_end_native_tracking(self):
        node=Mapper.__new__(Mapper);node.core=self.core;node.run_dir=self.directory
        node.geometry=self.geometry;node.frames=4;node.pose_source='simulation';node.scanning=True
        node.publish_status=lambda:None;node.export=lambda:None
        self.core.end_process=lambda:(_ for _ in ()).throw(AssertionError('must never finalize'))
        local=self.core.local_map_manager
        node.save_snapshot()
        self.assertTrue(node.scanning);self.assertTrue(node.saved);self.assertFalse(node.dirty)
        self.assertIs(self.core.local_map_manager,local);self.assertEqual(local.local_map[0].observed_num,4)
        self.assertEqual(node.state,'mapping')

    def test_reload_uses_committed_geometry_not_unsaved_live_preview(self):
        self.save();self.geometry.points[:]=8;self.geometry.save(self.directory/'geometry.npz')
        node=Mapper.__new__(Mapper);node.core=self.make_core(self.cfg);node.geometry=ObservedGeometry()
        node.cfg=self.cfg;node.cfg.preload_global_map=False;node.cfg.preload_path=''
        node.restore_checkpoint(self.directory)
        self.assertTrue(node.saved);self.assertEqual(node.frames,4)
        np.testing.assert_array_equal(node.geometry.points,[[0,0,0]])
        self.assertEqual(node.instances.path,self.directory/'instance-ids.json')

    def test_checkpoint_pointer_cannot_escape_the_map(self):
        (self.directory/'checkpoint.json').write_text('{"version":"../../another-map"}')
        with self.assertRaises(ValueError):checkpoint_directory(self.directory)

    def test_local_only_snapshot_is_saved_and_can_resume_without_global_objects(self):
        self.core.global_map_manager.global_map=[]
        self.save();path=checkpoint_directory(self.directory)
        restored=self.make_core(self.cfg);restore_runtime(restored,path/'runtime-state.pkl')
        self.assertFalse(restored.global_map_manager.global_map)
        self.assertEqual(len(restored.local_map_manager.local_map),1)
        self.assertTrue(catalog(self.root)[0]['saved'])

    def test_first_legacy_resume_saves_baseline_before_scanning(self):
        node=Mapper.__new__(Mapper);node.saved=True;node.snapshot_version=None;node.scanning=False
        events=[]
        def save():
            self.assertFalse(node.scanning);events.append('baseline');node.snapshot_version='baseline'
        node.save_snapshot=save;node.cancel_navigation=lambda:events.append('cancel')
        node.resume_scanning();self.assertTrue(node.scanning)
        self.assertEqual(events,['baseline','cancel'])

    def test_unavailable_navigation_does_not_stop_online_scanning(self):
        node=Mapper.__new__(Mapper);node.base_pose=np.eye(4);node.scanning=True
        node.core=SimpleNamespace(request_navigation=lambda *args:None)
        node.publish_path=lambda *args:None;node.capture_native_path=lambda:False
        node.cancel_navigation=lambda:None;node.publish_status=lambda:None
        self.assertFalse(node.plan('chair'))
        self.assertTrue(node.scanning);self.assertEqual(node.state,'navigation_unavailable')
        self.assertTrue(node.query_error)


if __name__=='__main__':unittest.main(verbosity=2)
