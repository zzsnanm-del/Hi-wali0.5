"""Read-only short probe of robot-height navigation clearance."""
from pathlib import Path
import json,numpy as np,cv2,open3d as o3d
from scipy.ndimage import distance_transform_edt
ROOT=Path('/task');source=Path(json.load(open(ROOT/'state/active-graph.json'))['path']);cloud=o3d.io.read_point_cloud(str(source/'graph/floors/0.ply'));p=np.asarray(cloud.points);origin=p.min(0);floor=json.load(open(source/'graph/floors/0.json'))['floor_zero_level'];support=cv2.imread(str(source/'graph/nav_graph/floor_region.png'),0)>0;shape=support.shape
meta=json.load(open(source/'map-info.json'));files=sorted((ROOT/'data/val'/meta['scene']/'pose').glob('*.txt'));M=np.array([[1,0,0,0],[0,0,1,0],[0,-1,0,0],[0,0,0,1.]])
a=json.load(open(ROOT/'config/active-robot.json'));r=json.load(open(ROOT/a['scene']/'manifest.json'))['robot'];bc=np.eye(4);bc[:3,:3]=r['camera_optical_rotation_base'];bc[:3,3]=r['camera_position_base'];inverse=np.linalg.inv(bc)
base=[]
for f in files:
 cam=M.T@np.loadtxt(f).reshape(4,4)@np.diag([1.,-1.,-1.,1.]);base.append((cam@inverse)[:3,3])
base=np.array(base);grid=np.rint(np.c_[-base[:,1]-origin[2],base[:,0]-origin[0]]/.03).astype(int)
for row,col in grid:
 if 0<=row<shape[0] and 0<=col<shape[1]:cv2.circle(support.view(np.uint8),(int(col),int(row)),int(.3/.03),1,-1)
y,x=np.indices(shape);xx=origin[0]+x*.03
for top in [.5,.55,.6,.7,1.5]:
 mask=(p[:,1]>floor+.12)&(p[:,1]<floor+top);obs=np.zeros(shape,np.uint8);cells=np.floor((p[mask][:,[2,0]]-origin[[2,0]])/.03).astype(int);obs[cells[:,0],cells[:,1]]=1
 free=support&(distance_transform_edt(obs==0)*.03>=.26);n,labels,stats,_=cv2.connectedComponentsWithStats(free.astype(np.uint8),8);major=[]
 for label in np.argsort(stats[1:,4])[::-1][:3]+1:
  q=labels==label;major.append(dict(area=int(stats[label,4]),A=int((q&(xx<4.4)).sum()),B=int((q&(xx>9.6)).sum())))
 print(json.dumps(dict(max_height=top,free=int(free.sum()),components=major)))
