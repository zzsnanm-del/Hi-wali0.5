"""Same-video-time comparison of native streaming and windowed outputs."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
roots={'streaming10fps':Path('/previous'),'streaming2fps':Path('/experiment2'),'windowed10fps':Path('/output')}
dest=roots['windowed10fps']/'diagnostics';dest.mkdir(exist_ok=True)
measurements={};camera_stats={};time_map={}
for name,r in roots.items():
    m=json.loads((r/'run_manifest.json').read_text());a=json.loads((r/'pose_convention_audit.json').read_text())['pairs']['saved_as_w2c']
    gap=round(m['sample_fps']); measurements[name]={}
    for p in a:
        if p['j']-p['i']!=gap:continue
        vi=m['frames'][p['i']]['video_frame']; vj=m['frames'][p['j']]['video_frame']
        measurements[name][(vi,vj)]=p['depth_relative_median'];time_map[(vi,vj)]=m['frames'][p['i']]['time_seconds']
    c=np.load(r/'cameras.npz');T=c['camera_to_world'];t=c['time_seconds']
    gap_half=round(m['sample_fps']/2);idx=np.arange(0,len(T)-gap_half,gap_half)
    RR=np.einsum('nji,njk->nik',T[idx,:3,:3],T[idx+gap_half,:3,:3])
    ang=np.rad2deg(np.arccos(np.clip((np.trace(RR,axis1=1,axis2=2)-1)/2,-1,1)))
    camera_stats[name]={'rotation_halfsecond_p50_p95_max_deg':np.percentile(ang,[50,95,100]).tolist(),'rotation_halfsecond_over_45deg_count':int((ang>45).sum())}
    if name=='windowed10fps':
        RR=np.einsum('nji,njk->nik',T[:-1,:3,:3],T[1:,:3,:3]);angle=np.rad2deg(np.arccos(np.clip((np.trace(RR,axis1=1,axis2=2)-1)/2,-1,1)))
        worst=np.argsort(angle)[-8:][::-1];camera_stats[name]['worst_adjacent']=[{'i':int(i),'t_s':float(t[i]),'deg':float(angle[i])} for i in worst]
        camera_stats[name]['previous_bad_frame3424_adjacent_deg']=float(angle[3424])
common=sorted(set.intersection(*(set(v) for v in measurements.values())))
report={'scope':'Same start/end source video frames, about 1s separation; projected depth disagreement includes both pose and depth error, not metric ground-truth accuracy.',
 'matched_pairs':len(common),'all_medians':{name:float(np.median([values[k] for k in common])) for name,values in measurements.items()},'minute_groups':[], 'camera_stats':camera_stats}
for minute in range(8):
    keys=[k for k in common if minute*60<=time_map[k]<(minute+1)*60]
    if keys:report['minute_groups'].append({'minute':minute,'pairs':len(keys),'medians':{name:float(np.median([values[k] for k in keys])) for name,values in measurements.items()}})
meta=np.load(roots['windowed10fps']/'predictions/meta.npz');scales=meta['chunk_scales'].ravel()
report['window_count']=len(scales);report['native_chunk_scales']=scales.tolist()
(dest/'windowed_comparison.json').write_text(json.dumps(report,indent=2))
fig,axs=plt.subplots(2,1,figsize=(12,7))
for name,values in measurements.items():axs[0].plot([time_map[k] for k in common],[values[k] for k in common],'.-',label=name,lw=.7)
axs[0].set_ylabel('Relative depth disagreement');axs[0].set_title('Identical video pairs, ~1s apart; no ground-truth accuracy claim');axs[0].legend()
axs[1].plot(t[:-1],angle,lw=.7);axs[1].set_ylabel('Adjacent rotation (degrees)');axs[1].set_xlabel('Video seconds');axs[1].set_title('New windowed prediction, ~0.1s intervals')
for b in range(216,len(t),216):axs[1].axvline(t[b],c='gray',alpha=.2,lw=.5)
fig.tight_layout();fig.savefig(dest/'windowed_comparison.png',dpi=130);plt.close(fig)
print(json.dumps(report))
