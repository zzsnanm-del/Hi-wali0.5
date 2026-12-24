import sqlite3,json,math
from pathlib import Path
import numpy as np
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2
conn=sqlite3.connect('file:/bag/navigation_full_20261017_144214_0.db3?mode=ro',uri=True);topics={name:i for i,name in conn.execute('select id,name from topics')};t0=conn.execute('select min(timestamp) from messages').fetchone()[0]
def stamp(s):return s.sec+s.nanosec*1e-9
def matrix(q):
 q=q/np.linalg.norm(q);x,y,z,w=q
 return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
odom=[]
for rt,data in conn.execute('select timestamp,data from messages where topic_id=? order by timestamp',(topics['/utlidar/robot_odom'],)):
 m=deserialize_message(data,Odometry);p=m.pose.pose;odom.append([stamp(m.header.stamp),p.position.x,p.position.y,p.position.z,p.orientation.x,p.orientation.y,p.orientation.z,p.orientation.w])
odom=np.array(odom);times=odom[:,0];out=Path('/analysis');arrays={};summary={}
windows={'initial': (153,158), 'start_a': (195,198), 'start_b': (192,195), 'far_a': (215,220), 'far_b': (280,285), 'final': (305,310)}
for name,(lo,hi) in windows.items():
 body=[];world=[];poses=[];counts=[];native_stamps=[]
 for rt,data in conn.execute('select timestamp,data from messages where topic_id=? and timestamp between ? and ? order by timestamp',(topics['/utlidar/cloud_base'],int(t0+lo*1e9),int(t0+hi*1e9))):
  m=deserialize_message(data,PointCloud2);ct=stamp(m.header.stamp);j=min(max(int(np.searchsorted(times,ct)),1),len(odom)-1);u=np.clip((ct-times[j-1])/(times[j]-times[j-1]),0,1);p=(1-u)*odom[j-1,1:4]+u*odom[j,1:4];q0=odom[j-1,4:8];q1=odom[j,4:8];q1=q1 if q0@q1>=0 else -q1;q=(1-u)*q0+u*q1;q/=np.linalg.norm(q);R=matrix(q)
  fields={f.name:f.offset for f in m.fields};dtype=np.dtype({'names':['x','y','z'],'formats':['<f4']*3,'offsets':[fields[k] for k in ['x','y','z']],'itemsize':m.point_step});a=np.ndarray((m.height,m.width),dtype=dtype,buffer=m.data,strides=(m.row_step,m.point_step)).ravel();xyz=np.c_[a['x'],a['y'],a['z']].astype(float);local=xyz.copy();xyz=local@R.T+p;rr=np.linalg.norm(local[:,:2],axis=1);valid=np.all(np.isfinite(xyz),axis=1)&(np.linalg.norm(xyz,axis=1)>.01)&(rr>.6)&(rr<8)&(xyz[:,2]>.15)&(xyz[:,2]<1.8)
  body.append(local[valid].astype('f4'));world.append(xyz[valid].astype('f4'));poses.append(np.r_[p,q]);counts.append([len(xyz),int(valid.sum())]);native_stamps.append(ct)
 arrays[name]=np.concatenate(body);arrays[name+'_world']=np.concatenate(world);arrays[name+'_poses']=np.array(poses);arrays[name+'_native_stamps']=np.array(native_stamps);summary[name]={'window':[lo,hi],'frames':len(body),'points':len(arrays[name]),'median_frame_points':np.median(counts,axis=0).tolist(),'pose_mean':np.mean(poses,axis=0).tolist()}
np.savez_compressed(out/'windows.npz',**arrays);(out/'windows_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
