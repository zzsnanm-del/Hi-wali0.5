import numpy as np,json
from pathlib import Path
from scipy.spatial.transform import Rotation
r=Path('work/measured-distance-audit');d=np.load(r/'windows.npz');tr=np.load(r/'trajectories.npz');m=json.loads((r/'map_alignment.json').read_text());regs=json.loads((r/'registration.json').read_text())
def avg(name,key='odom'):
 lo,hi=m[name]['window'];a=tr[key][(tr['t']>=lo)&(tr['t']<=hi)];return np.r_[a[:,:2].mean(0),np.arctan2(np.sin(a[:,2]).mean(),np.cos(a[:,2]).mean())]
def tilt(n):
 a=d[n+'_poses'];R=Rotation.from_quat(a[:,3:]).mean().as_matrix();y=np.arctan2(R[1,0],R[0,0]);H=np.eye(4);H[:3,:3]=Rotation.from_euler('z',-y).as_matrix()@R;H[2,3]=a[:,2].mean();return H
out={'external_distance_m_approx':2.63,'valid_second_motion':{'start_static_seconds':[195,198],'end_static_seconds':[215,220]},'note':'Only the second forward segment is measured. External measurement uncertainty not quantified; no calibration gain applied.'}
a=avg('start_a');b=avg('far_a');out['native_odom_distance_m']=float(np.linalg.norm(b[:2]-a[:2]));out['native_yaw_change_deg']=float(np.degrees(b[2]-a[2]));out['current_amcl_map_distance_m']=float(np.linalg.norm(np.array(m['far_a']['current_pose'])[:2]-np.array(m['start_a']['current_pose'])[:2]));out['nearby_mapfit_distance_m']=float(np.linalg.norm(np.array(m['far_a']['nearby_fit']['pose'])[:2]-np.array(m['start_a']['nearby_fit']['pose'])[:2]));out['body_registration']=[]
for n in ['far_a','far_b']:
 v=next(x for x in regs if x['source']==n and x['target']=='start_a');H=tilt('start_a')@np.array(v['best']['H'])@np.linalg.inv(tilt(n));out['body_registration'].append({'end_window':n,'distance_m':float(np.linalg.norm(H[:2,3])),'delta_xy_m':H[:2,3].tolist(),'yaw_change_deg':float(np.degrees(np.arctan2(H[1,0],H[0,0]))),'symmetric_coverage_10cm':v['best']['symmetric_coverage'],'rmse_m':v['best']['rmse_m']})
for key in ['native_odom_distance_m','current_amcl_map_distance_m','nearby_mapfit_distance_m']:
 out[key+'_difference_from_approx_measurement_m']=out[key]-2.63
out['native_odom_fraction_of_measured']=out['native_odom_distance_m']/2.63
(r/'comparison.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
