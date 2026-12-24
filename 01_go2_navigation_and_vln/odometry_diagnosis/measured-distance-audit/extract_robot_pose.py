import sqlite3,json,math
from pathlib import Path
import numpy as np
from rclpy.serialization import deserialize_message
from geometry_msgs.msg import PoseStamped
p=next(Path('/bag').glob('*.db3'));c=sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True);tid=c.execute("select id from topics where name='/utlidar/robot_pose'").fetchone()[0];t0=c.execute('select min(timestamp) from messages').fetchone()[0];rows=[];frames={}
for rt,data in c.execute('select timestamp,data from messages where topic_id=? order by timestamp',(tid,)):
 m=deserialize_message(data,PoseStamped);p=m.pose.position;q=m.pose.orientation;frames[m.header.frame_id]=frames.get(m.header.frame_id,0)+1;rows.append([(rt-t0)*1e-9,m.header.stamp.sec+m.header.stamp.nanosec*1e-9,p.x,p.y,p.z,q.x,q.y,q.z,q.w])
np.savez_compressed('/analysis/robot_pose.npz',pose=np.array(rows));Path('/analysis/robot_pose_frames.json').write_text(json.dumps(frames));print(frames)
