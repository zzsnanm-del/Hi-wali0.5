import numpy as np,json,math
from pathlib import Path
r=Path('work/measured-distance-audit');d=np.load(r/'extracted.npz');s=json.loads((r/'extraction_summary.json').read_text());t0=s['time_range_ns'][0]*1e-9
wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
avg=lambda a:np.r_[a[:,:2].mean(0),np.arctan2(np.sin(a[:,2]).mean(),np.cos(a[:,2]).mean())]
def clean(a):
 a=a[np.argsort(a[:,1],kind='stable')];return a[np.r_[np.diff(a[:,1])>0,True]]
def interp(a,t):
 a=clean(a);v=np.column_stack([np.interp(t,a[:,1],np.unwrap(a[:,i]) if i==5 else a[:,i]) for i in [2,3,5]]);v[(t<a[0,1]-.1)|(t>a[-1,1]+.1)]=np.nan;return v

o=d['/odom'];mo=d['TF:map>odom'];tf=d['TF:odom>base_footprint'];am=d['/amcl_pose'];init=d['/initialpose'] if '/initialpose' in d else np.empty((0,10));scan=d['/scan'];t=o[:,1];p=o[:,[2,3,5]];m=interp(mo,t);ma=mo.copy();ma[:,1]-=.5;mc=interp(ma,t)
def compose(m,p):
 c=np.cos(m[:,2]);ss=np.sin(m[:,2]);return np.c_[m[:,0]+c*p[:,0]-ss*p[:,1],m[:,1]+ss*p[:,0]+c*p[:,1],wrap(m[:,2]+p[:,2])]
mapped=compose(m,p);corrected=compose(mc,p)
res={'duration':s['duration_seconds'],'initialposes':[{'t':float(v[0]-t0),'pose':v[[2,3,5]].tolist()} for v in init],'rates':{},'blocks':[],'scan_bins':np.quantile(scan[:,3],[0,.5,1]).tolist(),'scan_amcl60':np.quantile(scan[:,4],[0,.5,1]).tolist()}
for k,a in [('odom',o),('raw',d['/utlidar/robot_odom']),('scan',scan),('amcl',am),('map_odom',mo)]:
 g=np.diff(a[:,0]);res['rates'][k]={'count':len(a),'rate':float((len(a)-1)/(a[-1,0]-a[0,0])),'max_gap':float(g.max()),'age_median':float(np.median(a[:,0]-a[:,1])),'age_p99':float(np.quantile(a[:,0]-a[:,1],.99))}
for start in np.arange(0,s['duration_seconds'],5):
 mask=(t-t0>=start)&(t-t0<start+5)
 if mask.sum()<2:continue
 q=p[mask];v=corrected[mask];res['blocks'].append({'t':float(start),'xy':q[:,:2].mean(0).tolist(),'yaw_deg':float(np.degrees(avg(q)[2])),'path':float(np.linalg.norm(np.diff(q[:,:2],axis=0),axis=1).sum()),'turn_deg':float(np.degrees(np.abs(wrap(np.diff(q[:,2]))).sum())),'map_xy':v[:,:2].mean(0).tolist(),'amcl_n':int(np.sum((am[:,0]-t0>=start)&(am[:,0]-t0<start+5)))})
lookup={round(v[1],6):v for v in tf};errors=[]
for v in o:
 vv=lookup.get(round(v[1],6))
 if vv is not None:errors.append([np.linalg.norm(v[2:4]-vv[2:4]),abs(wrap(v[5]-vv[5]))])
res['odom_tf_match']={'n':len(errors),'max':np.max(errors,axis=0).tolist()};res['final_amcl_std']=np.sqrt(am[-1,[6,8,9]]).tolist()
(r/'analysis.json').write_text(json.dumps(res,indent=2));np.savez_compressed(r/'trajectories.npz',t=t-t0,odom=p,mapped=mapped,corrected=corrected,map_odom=m,am_t=am[:,0]-t0,am_pose=am[:,[2,3,5]],init_t=init[:,0]-t0,init_pose=init[:,[2,3,5]])
print(json.dumps({k:v for k,v in res.items() if k!='blocks'},indent=2))
for b in res['blocks']:print('BLOCK',round(b['t']),*[round(v,3) for v in b['xy']],round(b['yaw_deg'],1),round(b['path'],3),round(b['turn_deg'],1),b['amcl_n'])
