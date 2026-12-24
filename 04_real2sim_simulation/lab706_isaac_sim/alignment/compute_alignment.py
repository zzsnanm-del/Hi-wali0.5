from pathlib import Path
import numpy as np,json
from scipy.spatial.transform import Rotation
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
sample=np.load(p/'reference_sample.npz');xyz=sample['xyz'];colors=sample['colors'];planes=json.loads((p/'planes.json').read_text())
f=np.array(planes[1]['equation']);m=np.abs(xyz@f[:3]+f[3])<.025
floorpts=xyz[m];center=floorpts.mean(0);_,_,vt=np.linalg.svd(floorpts-center,full_matrices=False);fn=vt[-1]
if fn[1]<0:fn=-fn
up=-fn;d=-fn@center
wall=np.array(planes[6]['equation']);m=(np.abs(xyz@wall[:3]+wall[3])<.04)&((xyz-center)@up>.2)
wp=xyz[m];_,_,vt=np.linalg.svd(wp-wp.mean(0),full_matrices=False);yn=vt[-1]
yn-=up*(yn@up);yn/=np.linalg.norm(yn)
if yn[2]<0:yn=-yn
x=np.cross(yn,up);x/=np.linalg.norm(x);y=np.cross(up,x)
R=np.stack([x,y,up]);T=np.eye(4);T[:3,:3]=R;T[:3,3]=-R@center
aligned=xyz@R.T+T[:3,3]
report={'source_ply':str(Path.home() / '桌面/706/706-point_cloud.ply'),'convention':'right-handed; Z up; floor at Z=0; XY axes parallel to main walls; origin at centroid of fitted floor patch','scale_changed':False,'metric_scale_verified':False,'source_to_aligned_matrix':T.tolist(),'rotation_euler_xyz_degrees':Rotation.from_matrix(R).as_euler('xyz',degrees=True).tolist(),'floor_inliers':int(len(floorpts)),'wall_inliers':int(len(wp)),'floor_plane_raw':[float(v) for v in [*fn,d]],'floor_z_residual_median_in_source_units':float(np.median(np.abs((floorpts-center)@up))),'rotation_determinant':float(np.linalg.det(R)),'aligned_bounds_1_to_99_percent':np.quantile(aligned,[.01,.99],axis=0).tolist()}
(p/'alignment.json').write_text(json.dumps(report,indent=2));np.savez(p/'aligned_preview.npz',xyz=aligned,colors=colors)
fig,axs=plt.subplots(1,3,figsize=(18,6))
for ax,(u,v),title in zip(axs,[(0,1),(0,2),(1,2)],['Top: XY','Front: XZ','Side: YZ']):
 ax.scatter(aligned[:,u],aligned[:,v],c=colors,s=.6,linewidths=0);ax.set_aspect('equal');ax.set_xlabel('XYZ'[u]);ax.set_ylabel('XYZ'[v]);ax.set_title(title);ax.grid(alpha=.3);ax.axhline(0,color='red',lw=.8);ax.axvline(0,color='green',lw=.8)
fig.tight_layout();fig.savefig(p/'aligned_projections.png',dpi=130)
print(json.dumps(report,indent=2))
