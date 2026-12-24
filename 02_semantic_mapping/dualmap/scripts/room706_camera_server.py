"""Render 706 RGB-D from the live Go2 physics state; never integrate physics."""
import argparse
import json
from pathlib import Path
import socket
import sys
import time
import traceback

import mujoco
import numpy as np
from PIL import Image
from state_codec import decode_state
from osmo360_real2sim.transport import ConnectionClosed,recv_packet,send_packet


class Renderer:
    def __init__(self,args):
        self.args=args
        self.model=mujoco.MjModel.from_xml_path(str(args.scene/'scene.xml'))
        self.data=mujoco.MjData(self.model)
        self.renderer=mujoco.Renderer(self.model,height=args.height,width=args.width)
        self.options=mujoco.MjvOption();self.options.geomgroup[3]=0
        self.physics=socket.create_connection(('127.0.0.1',args.physics_port),timeout=60)
        self.physics.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
        self.layout=None;self.frames=0
        self.status=self.rpc(dict(op='status'))
        assert self.status['physics_authority_count']==1 and self.status['actuated_motion']

    def rpc(self,request):
        send_packet(self.physics,request);state,blobs=recv_packet(self.physics)
        if not state.get('ok'):raise RuntimeError(state.get('error','Physics failure'))
        if 'pose_layout' in state:self.layout=state['pose_layout']
        if state.get('state_encoding')=='render-poses-f32-v1':state=decode_state(state,blobs,self.layout)
        return state

    def step(self,request):
        started=time.monotonic()
        state=self.rpc(dict(op='step',dt=request.get('dt',.05),command=request.get('command',[0.]*5),include_qpos=True))
        self.data.qpos[:]=state['qpos'];self.data.qvel[:]=state['qvel']
        mujoco.mj_forward(self.model,self.data)  # kinematics/diagnostics only, no mj_step
        self.renderer.update_scene(self.data,camera='robot_rgbd',scene_option=self.options)
        rgb=self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        depth=self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        depth[~np.isfinite(depth)|(depth>=20.)]=0.
        # Assert the reported optical pose agrees with the renderer camera.
        cid=mujoco.mj_name2id(self.model,mujoco.mjtObj.mjOBJ_CAMERA,'robot_rgbd')
        optical=np.eye(4);optical[:3,3]=self.data.cam_xpos[cid]
        optical[:3,:3]=self.data.cam_xmat[cid].reshape(3,3)@np.diag([1.,-1.,-1.])
        error=float(np.max(np.abs(optical-np.asarray(state['truth_camera_pose']))))
        if error>2e-4:raise ValueError(f'Camera pose synchronization error: {error}')
        self.frames+=1
        compact={k:v for k,v in state.items() if k not in ('rigid_poses_map','articulated_link_poses_map','robot_body_poses_map','qpos','qvel','pose_layout')}
        result={**compact,'ok':True,'width':self.args.width,'height':self.args.height,
                'observation_representation':'706 USD-derived scene RGB-D; synchronized live Go2 joints and movable cases',
                'source_gs_used_for_camera':False,'source_semantic_labels_used_for_map':False,
                'render_physics_steps':0,'camera_pose_max_error':error,
                'cad_render_ms':(time.monotonic()-started)*1000}
        if self.frames==1 or self.frames%100==0:
            Image.fromarray(rgb).save(self.args.run/'camera-706-latest.png')
            (self.args.run/'camera-706-status.json').write_text(json.dumps(result))
        return result,(rgb.tobytes(),np.ascontiguousarray(depth,dtype=np.float32).tobytes())


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--scene',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True);parser.add_argument('--port',type=int,default=15712)
    parser.add_argument('--physics-port',type=int,default=15711)
    parser.add_argument('--width',type=int,default=480);parser.add_argument('--height',type=int,default=272)
    args=parser.parse_args();args.run.mkdir(exist_ok=True,parents=True);render=Renderer(args)
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1);listener.bind(('127.0.0.1',args.port));listener.listen(1)
        print(f'ROOM706_CAMERA_READY 127.0.0.1:{args.port}',flush=True)
        while True:
            stream,_=listener.accept()
            with stream:
                stream.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
                try:
                    while True:
                        request,_=recv_packet(stream)
                        if request.get('op')=='step':
                            result,blobs=render.step(request);send_packet(stream,result,blobs)
                        elif request.get('op')=='status':send_packet(stream,render.status)
                        else:raise ValueError('Unsupported sensor operation')
                except (ConnectionClosed,OSError):pass
                except Exception as exc:
                    traceback.print_exc();send_packet(stream,dict(ok=False,error=str(exc)))


if __name__=='__main__':main()
