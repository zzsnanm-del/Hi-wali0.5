import collections,json,math,os,sqlite3
import numpy as np
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

bag='/bag/drift_localization_v2_frames10_run1_0.db3'
conn=sqlite3.connect('file:'+bag+'?mode=ro',uri=True)
topics={i:(name,typ) for i,name,typ in conn.execute('select id,name,type from topics')}
counts={topics[i][0]:n for i,n in conn.execute('select topic_id,count(*) from messages group by topic_id')}
classes={i:get_message(typ) for i,(name,typ) in topics.items() if name not in ('/utlidar/cloud_deskewed','/trans_cloud')}
rows=collections.defaultdict(list);edges=collections.Counter();frames=collections.Counter();latest_map=None
first_ns,last_ns=conn.execute('select min(timestamp),max(timestamp) from messages').fetchone()

def stamp(h):return h.sec+h.nanosec*1e-9
def yaw(q):return math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
for tid,t,data in conn.execute('select topic_id,timestamp,data from messages order by timestamp'):
 if tid not in classes:continue
 name=topics[tid][0];m=deserialize_message(data,classes[tid]);rt=t*1e-9
 if name in ('/odom','/utlidar/robot_odom'):
  p=m.pose.pose;v=m.twist.twist;frames[(name,m.header.frame_id,m.child_frame_id)]+=1
  rows[name].append([rt,stamp(m.header.stamp),p.position.x,p.position.y,p.position.z,yaw(p.orientation),v.linear.x,v.linear.y,v.angular.z])
 elif name in ('/tf','/tf_static'):
  for tf in m.transforms:
   key=(tf.header.frame_id,tf.child_frame_id);edges[key]+=1
   if key in (('map','odom'),('odom','base_footprint'),('base_footprint','base_link')):
    p=tf.transform.translation;q=tf.transform.rotation
    rows['TF:'+key[0]+'>'+key[1]].append([rt,stamp(tf.header.stamp),p.x,p.y,p.z,yaw(q),q.x,q.y,q.z,q.w])
 elif name in ('/amcl_pose','/initialpose'):
  p=m.pose.pose;c=m.pose.covariance;q=p.orientation
  rows[name].append([rt,stamp(m.header.stamp),p.position.x,p.position.y,p.position.z,yaw(q),c[0],c[1],c[7],c[35]])
 elif name=='/scan':
  r=np.asarray(m.ranges);valid=np.isfinite(r)&(r>=m.range_min)&(r<m.range_max);step=max(1,(len(r)-1)//59)
  rows[name].append([rt,stamp(m.header.stamp),len(r),int(valid.sum()),int(valid[::step].sum())]); rows['scan_ranges'].append(r.tolist())
 elif name=='/map':
  a=np.asarray(m.data,dtype=np.int16);origin=m.info.origin
  rows[name].append([rt,stamp(m.header.stamp),m.info.width,m.info.height,m.info.resolution,origin.position.x,origin.position.y,yaw(origin.orientation),int((a>=0).sum()),int((a==0).sum()),int((a>=65).sum())])
  latest_map=(a.reshape(m.info.height,m.info.width),m.info.resolution,origin.position.x,origin.position.y)

out='/analysis';os.makedirs(out,exist_ok=True)
arrays={k:np.asarray(v) for k,v in rows.items()}
np.savez_compressed(out+'/extracted.npz',**arrays)
if latest_map:
 np.savez_compressed(out+'/last_map.npz',grid=latest_map[0],resolution=latest_map[1],x=latest_map[2],y=latest_map[3])
summary={'bag':bag,'duration_seconds':(last_ns-first_ns)*1e-9,'message_counts':counts,'frames':{'|'.join(k):v for k,v in frames.items()},'tf_edges':{'|'.join(k):v for k,v in edges.items()},'time_range_ns':[first_ns,last_ns]}
with open(out+'/extraction_summary.json','w') as f:json.dump(summary,f,indent=2)
print(json.dumps(summary,indent=2))
