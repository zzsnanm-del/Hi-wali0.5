"""Read-only CPU diagnosis of saved predictions; no reconstruction changes."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path('/output'); D=R/'diagnostics'; D.mkdir(exist_ok=True)
c=np.load(R/'cameras.npz'); T=c['camera_to_world']; times=c['time_seconds']; K=c['intrinsic']; n=len(T)
origin=T[0,:3,3]; basis=T[0,:3,:3]; centers=(T[:,:3,3]-origin)@basis
steps=np.linalg.norm(np.diff(centers,axis=0),axis=1)
rel=np.einsum('nji,njk->nik',T[:-1,:3,:3],T[1:,:3,:3])
angles=np.rad2deg(np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)/2,-1,1)))
a=json.loads((R/'pose_convention_audit.json').read_text())['pairs']['saved_as_w2c']
files=sorted((R/'predictions').glob('frame_*.npz'))
keys=np.zeros(n,bool); ps=[]; colors=[]; ids=[]; sharp=[]; stats=[]
import cv2
for i in range(0,n,20):
    with np.load(files[i]) as f:
        dep=f['depth'].squeeze(); conf=f['depth_conf']; rgb=f['images']; h,w=dep.shape
        yy,xx=np.mgrid[2:h:5,2:w:5]; z=dep[yy,xx].ravel()
        pc=(np.c_[xx.ravel(),yy.ravel(),np.ones(xx.size)]@np.linalg.inv(K[i]).T)*z[:,None]
        p=pc@T[i,:3,:3].T+T[i,:3,3]
        good=(conf[yy,xx].ravel()>=2)&(z>0)&np.isfinite(p).all(1)
        ps.append(((p[good]-origin)@basis).astype('f4'));colors.append(rgb[yy,xx].reshape(-1,3)[good]);ids.append(np.full(good.sum(),i))
        sharp.append([i,float(cv2.Laplacian(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.CV_64F).var())])
p=np.concatenate(ps); rgb=np.concatenate(colors); ids=np.concatenate(ids)
# Native keyframes are 8 scale frames followed by interval 14 (recorded run).
keys[:8]=True;keys[8::14]=True
top=np.argsort(steps)[-12:][::-1]
summary={'coordinate_system':'initial camera right/down/forward; not gravity or metric calibrated',
 'top_steps':[{'i':int(i),'time_s':float(times[i]),'step_source_units':float(steps[i]),'rotation_deg':float(angles[i]),'i_keyframe_expected':bool(keys[i]),'j_keyframe_expected':bool(keys[i+1])} for i in top],
 'minute_groups':[], 'keyframe_transition_steps':{},'focal_y_px_percentiles':np.percentile(K[:,1,1],[0,10,50,90,100]).tolist()}
for minute in range(8):
    mask=(times[:-1]>=minute*60)&(times[:-1]<(minute+1)*60)
    if not mask.any():continue
    rows=[r for r in a if minute*60<=times[r['i']]<(minute+1)*60]
    summary['minute_groups'].append({'minute':minute,'step_median_p95_max':np.percentile(steps[mask],[50,95,100]).tolist(),
      'rotation_median_p95_deg':np.percentile(angles[mask],[50,95]).tolist(),
      'depth_error_gap2_median':float(np.median([r['depth_relative_median'] for r in rows if r['j']-r['i']==2])),
      'depth_error_gap10_median':float(np.median([r['depth_relative_median'] for r in rows if r['j']-r['i']==10])) if any(r['j']-r['i']==10 for r in rows) else None})
for label,mask in [('key_to_nonkey',keys[:-1]&~keys[1:]),('nonkey_to_key',~keys[:-1]&keys[1:]),('nonkey_to_nonkey',~keys[:-1]&~keys[1:])]:
    summary['keyframe_transition_steps'][label]=np.percentile(steps[mask],[50,95,99]).tolist()
(D/'alignment_summary.json').write_text(json.dumps(summary,indent=2))
fig,axs=plt.subplots(2,2,figsize=(13,11))
ax=axs[0,0];ax.scatter(p[:,0],p[:,2],c=rgb/255,s=.15,rasterized=True);sc=ax.scatter(centers[:,0],centers[:,2],c=times,s=2,cmap='turbo');fig.colorbar(sc,ax=ax,label='video seconds');ax.set_title('RGB points + time-colored camera trajectory');ax.set_aspect('equal')
ax=axs[0,1];ax.scatter(p[:,0],p[:,2],c=times[ids],cmap='turbo',s=.15,rasterized=True);ax.set_title('Points colored by observation time');ax.set_aspect('equal')
for ax in axs[0]:
    b=np.percentile(p[:,[0,2]],[1,99],axis=0);ax.set_xlim(b[:,0]);ax.set_ylim(b[:,1]);ax.set_xlabel('initial-camera right');ax.set_ylabel('initial-camera forward')
ax=axs[1,0];ax.plot(times[:-1],steps,lw=.5);ax.set_title('Consecutive camera translation (source units)');ax.set_xlabel('seconds')
ax=axs[1,1]
for gap in [2,10]:
    rows=[r for r in a if r['j']-r['i']==gap];ax.plot([times[r['i']] for r in rows],[r['depth_relative_median'] for r in rows],'.-',label=f'{gap/9.973:.1f}s apart',lw=.6)
ax.legend();ax.set_xlabel('seconds');ax.set_title('Projected depth disagreement (not absolute accuracy)')
fig.tight_layout();fig.savefig(D/'alignment_overview.png',dpi=140);plt.close(fig)
selected=[0,400,800,1200,1600,2000,2400,2800,3000,3200,3300,3400,3424,3500,3600,3800,4000,4200]
fig,axs=plt.subplots(6,3,figsize=(14,16))
for ax,i in zip(axs.ravel(),selected):
    with np.load(files[i]) as f:
        ax.imshow(f['images']);ax.set_title(f'frame {i} | {times[i]:.1f}s');ax.axis('off')
fig.tight_layout();fig.savefig(D/'video_contact_sheet.jpg',dpi=140);plt.close(fig)
fig,axs=plt.subplots(2,4,figsize=(16,8))
for col,i in enumerate([1600,3000,3424,3750]):
    with np.load(files[i]) as f:
        axs[0,col].imshow(f['images']);axs[0,col].set_title(f'frame {i} | {times[i]:.1f}s');dep=f['depth'].squeeze();axs[1,col].imshow(dep,cmap='turbo',vmin=0,vmax=np.percentile(dep,98));axs[1,col].set_title('Predicted depth (per-frame color range)')
for ax in axs.ravel():ax.axis('off')
fig.tight_layout();fig.savefig(D/'depth_examples.jpg',dpi=140);plt.close(fig)
print(json.dumps(summary))
