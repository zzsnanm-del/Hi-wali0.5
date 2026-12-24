import numpy as np,open3d as o3d,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
a=np.memmap(str(Path.home() / '桌面/706/706-point_cloud.ply'),dtype='<f4',mode='r',offset=1532,shape=(1728850,62))
m=np.isfinite(a[:,:3]).all(1)&(a[:,54]>-1.4)
ids=np.flatnonzero(m);rng=np.random.default_rng(706);ids=rng.choice(ids,min(90000,len(ids)),replace=False)
xyz=np.array(a[ids,:3],dtype=float);colors=np.clip(np.array(a[ids,6:9])*.28209479177387814+.5,0,1)
lo,hi=np.quantile(xyz,[.005,.995],axis=0);m=((xyz>=lo)&(xyz<=hi)).all(1);xyz=xyz[m];colors=colors[m]
np.savez(p/'reference_sample.npz',xyz=xyz,colors=colors)
pc=o3d.geometry.PointCloud();pc.points=o3d.utility.Vector3dVector(xyz)
planes=[]
for i in range(8):
 model,ind=pc.segment_plane(distance_threshold=.025,ransac_n=3,num_iterations=1600)
 x=np.asarray(pc.points)[ind]
 planes.append({'equation':list(model),'inliers':len(ind),'centroid':x.mean(0).tolist(),'quantiles':np.quantile(x,[.05,.95],axis=0).tolist()})
 pc=pc.select_by_index(ind,invert=True)
print(json.dumps(planes,indent=2),flush=True)
(p/'planes.json').write_text(json.dumps(planes,indent=2))
fig,axs=plt.subplots(1,3,figsize=(18,6))
for ax,(u,v) in zip(axs,[(0,1),(0,2),(2,1)]):
 ax.scatter(xyz[:,u],xyz[:,v],c=colors,s=.6,linewidths=0);ax.set_aspect('equal');ax.set_xlabel('XYZ'[u]);ax.set_ylabel('XYZ'[v]);ax.grid(alpha=.2)
fig.tight_layout();fig.savefig(p/'reference_projections.png',dpi=130)
