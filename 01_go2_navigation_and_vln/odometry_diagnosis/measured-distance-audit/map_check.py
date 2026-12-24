import numpy as np,json
from pathlib import Path
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.optimize import differential_evolution
r=Path('work/measured-distance-audit');d=np.load(r/'extracted.npz');tr=np.load(r/'trajectories.npz');mp=np.load(r/'last_map.npz');t0=json.loads((r/'extraction_summary.json').read_text())['time_range_ns'][0]*1e-9;grid=mp['grid'];res=float(mp['resolution']);origin=np.array([mp['x'],mp['y']]);field=distance_transform_edt(grid<65)*res;scan=d['/scan'];ranges=d['scan_ranges'];angle=-np.pi+np.arange(ranges.shape[1])*np.pi/360
windows={'initial': (153,158), 'start_a': (195,198), 'start_b': (192,195), 'far_a': (215,220), 'far_b': (280,285), 'final': (305,310)};out={};arrays={}
def transform(pts,p):
 c=np.cos(p[2]);s=np.sin(p[2]);return pts@np.array([[c,s],[-s,c]])+p[:2]
def distance(pts,p):
 xy=transform(pts,p);ij=(xy-origin)/res-.5;return map_coordinates(field,[ij[:,1],ij[:,0]],order=1,mode='constant',cval=1.)
def stats(dd):return {'median_m':float(np.median(dd)),'p80_m':float(np.quantile(dd,.8)),'mean_capped50cm_m':float(np.mean(np.minimum(dd,.5))),'fraction_10cm':float(np.mean(dd<.1)),'fraction_20cm':float(np.mean(dd<.2))}
for name,(lo,hi) in windows.items():
 mask=(scan[:,1]-t0>=lo)&(scan[:,1]-t0<=hi);ids=np.flatnonzero(mask)[::3];pts=[]
 for i in ids:
  rr=ranges[i];good=np.isfinite(rr)&(rr>=.3)&(rr<10);pts.append(np.c_[np.cos(angle[good])*rr[good],np.sin(angle[good])*rr[good]])
 pts=np.concatenate(pts);_,idx=np.unique(np.floor(pts/.04).astype(int),axis=0,return_index=True);pts=pts[idx];tm=(tr['t']>=lo)&(tr['t']<=hi);p=np.median(tr['corrected'][tm],axis=0)
 def cost(x):
  dd=np.minimum(distance(pts,x),.5);return np.mean(np.where(dd<.1,dd*dd,.2*dd-.01))
 opts=[]
 for seed in [17,31]:
  v=differential_evolution(cost,list(zip(p-np.array([.75,.75,np.deg2rad(15)]),p+np.array([.75,.75,np.deg2rad(15)]))),seed=seed,popsize=10,maxiter=90,tol=1e-5,polish=True);opts.append({'pose':v.x.tolist(),'cost':float(v.fun),'stats':stats(distance(pts,v.x))})
 best=min(opts,key=lambda v:v['cost']);out[name]={'window':[lo,hi],'points':len(pts),'current_pose':p.tolist(),'current_stats':stats(distance(pts,p)),'nearby_fit':best,'alternatives':opts,'xy_change_m':float(np.linalg.norm(np.array(best['pose'])[:2]-p[:2])),'yaw_change_deg':float(np.rad2deg(best['pose'][2]-p[2]))};arrays[name]=pts;(r/'map_alignment.json').write_text(json.dumps(out,indent=2));np.savez_compressed(r/'static_scans.npz',**arrays);print(name,json.dumps(out[name]),flush=True)
