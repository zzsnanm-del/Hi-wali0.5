"""Command gates must stop independently of mapping and UI availability."""
import math
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from nav_msgs.msg import Path as RosPath
from geometry_msgs.msg import PoseStamped
from control_node import Control
from map_settings import DEFAULTS, load_settings
import copy


class FakePublisher:
    def __init__(self):self.messages=[]
    def publish(self,m):self.messages.append(m)


class Gates(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory()
        now=time.monotonic()
        c=Control.__new__(Control)
        c.command_lock=threading.RLock();c.pub=FakePublisher();c.status_pub=FakePublisher()
        c.run=Path(self.directory.name);c.pose=np.array([0.,0.,0.]);c.pose_wall=now
        c.valid=True;c.valid_wall=now;c.created=now;c.depth_wall=now
        c.depth=np.full((30,40),2.,np.float32);c.obstacles=np.zeros((0,2))
        c.mode='teleop';c.reason='teleop';c.teleop=(.12,.0);c.teleop_until=now+5
        c.path=np.array([[0.,0.],[1.,0.]]);c.path_index=0;c.mapping_done=False
        c.last_trace=c.last_ui=now;c.trace=[];self.c=c
        c.target=None;c.auto_follow=False;c.mapper={};c.command_pub=FakePublisher();c.query_pub=FakePublisher()
        c.path_generation=0

    def tearDown(self):self.directory.cleanup()

    def assert_zero(self):
        self.assertTrue(self.c.pub.messages)
        m=self.c.pub.messages[-1]
        self.assertEqual((m.linear.x,m.angular.z),(0.,0.))

    def test_stale_pose_stops(self):
        self.c.pose_wall-=2;self.c.tick();self.assert_zero()

    def test_invalid_visual_localization_stops(self):
        self.c.valid=False;self.c.tick();self.assert_zero()

    def test_stale_depth_stops_translation(self):
        self.c.depth_wall-=2;self.c.tick();self.assert_zero()

    def test_near_depth_stops_translation(self):
        self.c.depth[:]=.3;self.c.tick();self.assert_zero()

    def test_predicted_footprint_stops(self):
        self.c.obstacles=np.array([[.4,0.]]);self.c.tick();self.assert_zero()

    def test_expired_manual_command_stops(self):
        self.c.teleop_until-=10;self.c.tick();self.assert_zero()

    def test_stop_is_immediate(self):
        self.c.command('stop');self.assert_zero();self.assertEqual(self.c.mode,'idle')

    def test_physics_window_stop_uses_controller(self):
        (self.c.run/'physics-ui-command.json').write_text(json.dumps(dict(id='stop-1',created=time.time(),command='stop')))
        self.c.poll_physics_ui();self.assert_zero();self.assertEqual(self.c.mode,'idle')
        self.assertEqual(self.c.physics_ui_ack['command'],'stop')

    def test_old_physics_window_request_is_not_replayed(self):
        (self.c.run/'physics-ui-command.json').write_text(json.dumps(dict(id='old-1',created=time.time()-10,command='stop')))
        self.c.poll_physics_ui();self.assertEqual(self.c.mode,'teleop');self.assertFalse(self.c.pub.messages)

    def test_console_drive_lease_expires(self):
        self.c.command('drive:0.13,0');self.c.teleop_until=time.monotonic()-.01
        self.c.tick();self.assert_zero()

    def test_console_go_requires_stable_objects_not_a_finished_map(self):
        self.c.mapper={};self.c.command('go:chair')
        self.assertEqual(self.c.reason,'no_semantic_objects')

    def test_navigation_can_query_while_mapping_without_saving(self):
        self.c.mapper=dict(global_objects=2,scanning=True,frozen=False)
        self.c.command('go:chair')
        self.assertEqual(self.c.query_pub.messages[-1].data,'chair')
        self.assertTrue(self.c.auto_follow)

    def test_saving_a_snapshot_does_not_cancel_current_navigation(self):
        self.c.mode='follow';self.c.command('save')
        self.assertEqual(self.c.mode,'follow');self.assertEqual(self.c.command_pub.messages[-1].data,'save')

    def test_null_target_stops_following_but_does_not_cancel_manual_drive(self):
        self.c.mode='follow';self.c.on_target(SimpleNamespace(data='null'))
        self.assert_zero();self.assertEqual(self.c.mode,'idle')
        self.c.mode='teleop';self.c.on_target(SimpleNamespace(data='null'))
        self.assertEqual(self.c.mode,'teleop')

    def test_mismatched_online_path_waits_for_matching_target(self):
        self.c.mode='follow';self.c.target=dict(path_stamp_ns=1)
        p=RosPath();p.header.frame_id='map';p.header.stamp.nanosec=2
        for x in (0.,.5):
            pose=PoseStamped();pose.pose.position.x=x;p.poses.append(pose)
        self.c.on_path(p)
        self.assert_zero();self.assertEqual(self.c.mode,'idle')
        self.assertIs(self.c.pending_native_path,p)
        commands=[];self.c.command=commands.append
        self.c.on_target(SimpleNamespace(data=json.dumps(dict(path_stamp_ns=2,label='chair'))))
        self.assertIsNone(self.c.pending_native_path)
        self.assertEqual(commands,['follow'])
        np.testing.assert_array_equal(self.c.path,[[0.,0.],[.5,0.]])

    def test_console_nonfinite_drive_is_ignored(self):
        old=self.c.teleop_until;self.c.command('drive:nan,0')
        self.assertEqual(self.c.teleop_until,old)

    def test_map_identity_change_invalidates_geometry_cache_and_path(self):
        c=self.c;c.map_id='old';c.mapper={};c.target={'label':'chair'}
        c.geometry=np.ones((4,3));c.last_geometry=123.;c.last_cloud=456.
        c.visual_map=c.run;c.map_pending=True
        destination=c.run.parent.parent/'maps'/'fresh'
        c.on_mapper(SimpleNamespace(data=json.dumps(dict(run=str(destination),map_id='fresh',state='new_map_ready'))))
        self.assertEqual(len(c.geometry),0);self.assertEqual(len(c.path),0)
        self.assertEqual(c.last_geometry,0.);self.assertEqual(c.last_cloud,0.)
        self.assertIsNone(c.visual_map);self.assertFalse(c.map_pending)

    def test_previous_ready_status_does_not_release_map_switch(self):
        c=self.c;c.map_id='old';c.map_pending=True;c.map_transition_seen=False
        status=dict(run=str(c.run.parent.parent/'runs/old'),map_id='old',state='map_reloaded')
        c.on_mapper(SimpleNamespace(data=json.dumps(status)))
        self.assertTrue(c.map_pending)
        status.update(transitioning=True,state='loading_map')
        c.on_mapper(SimpleNamespace(data=json.dumps(status)))
        status.update(transitioning=False,state='map_reloaded')
        c.on_mapper(SimpleNamespace(data=json.dumps(status)))
        self.assertFalse(c.map_pending)

    def test_nonfinite_path_is_rejected(self):
        p=RosPath();p.header.frame_id='map'
        for x in [0.,float('nan')]:
            pose=PoseStamped();pose.pose.position.x=x;p.poses.append(pose)
        self.c.on_path(p);self.assert_zero();self.assertEqual(len(self.c.path),0)

    def test_map_tuning_persists_without_changing_navigation(self):
        c=self.c;c.settings_file=c.run/'settings.json';c.map_settings=copy.deepcopy(DEFAULTS);c.settings_revision=0
        c.geometry=np.ones((20,3));c.obstacles=np.ones((10,2));before=c.path.copy()
        result=c.set_map_settings(dict(display=dict(max_height=.1,max_points=20000,labels=False)))
        self.assertEqual(result['revision'],1)
        self.assertFalse(load_settings(c.settings_file)['display']['labels'])
        self.assertEqual(len(c.geometry),20);self.assertEqual(len(c.obstacles),10)
        np.testing.assert_array_equal(c.path,before);self.assertEqual(c.mode,'teleop')

    def test_invalid_tuning_cannot_replace_persisted_settings(self):
        c=self.c;c.settings_file=c.run/'settings.json';c.map_settings=copy.deepcopy(DEFAULTS);c.settings_revision=0
        c.set_map_settings(dict(display=dict(point_size=.03)))
        before=c.settings_file.read_bytes()
        with self.assertRaises(ValueError):c.set_map_settings(dict(display=dict(point_size=-1)))
        self.assertEqual(c.settings_file.read_bytes(),before);self.assertEqual(c.settings_revision,1)


if __name__=='__main__':unittest.main(verbosity=2)
