"""Compare old/new predictions at matching video times (about 1s separation)."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path('/output');old=Path('/previous');dest=r/'diagnostics';dest.mkdir(exist_ok=True)
om=json.loads((old/'run_manifest.json').read_text());nm=json.loads((r/'run_manifest.json').read_text())
oa=json.loads((old/'pose_convention_audit.json').read_text())['pairs']['saved_as_w2c'];na=json.loads((r/'pose_convention_audit.json').read_text())['pairs']['saved_as_w2c']
previous={om['frames'][x['i']]['video_frame']:x for x in oa if x['j']-x['i']==10}
rows=[]
for x in na:
    if x['j']-x['i']!=2:continue
    original=nm['frames'][x['i']]['video_frame']
    if original not in previous:continue
    y=previous[original]
    assert om['frames'][y['j']]['video_frame']==nm['frames'][x['j']]['video_frame']
    rows.append({'video_time_s':nm['frames'][x['i']]['time_seconds'],'old_depth_relative_error':y['depth_relative_median'],'new_depth_relative_error':x['depth_relative_median']})
out={'scope':'Matched video times and about 1s separation; relative depth disagreement includes camera and depth errors; not ground-truth accuracy.',
 'old_selection':'9.973fps, keyframe_interval 14','new_selection':'1.995fps, keyframe_interval 1',
 'matched_pairs':len(rows),'all_pair_median_old_new':[float(np.median([x[k] for x in rows])) for k in ['old_depth_relative_error','new_depth_relative_error']],
 'minute_groups':[],'pairs':rows}
for minute in range(8):
    sel=[x for x in rows if minute*60<=x['video_time_s']<(minute+1)*60]
    if sel:out['minute_groups'].append({'minute':minute,'pairs':len(sel),'old_new_medians':[float(np.median([x[k] for x in sel])) for k in ['old_depth_relative_error','new_depth_relative_error']]})
for name,root in [('old',old),('new',r)]:
    c=np.load(root/'cameras.npz');T=c['camera_to_world'];t=c['time_seconds'];gap=5 if name=='old' else 1
    inds=np.arange(0,len(T)-gap,gap)
    RR=np.einsum('nji,njk->nik',T[inds,:3,:3],T[inds+gap,:3,:3])
    ang=np.rad2deg(np.arccos(np.clip((np.trace(RR,axis1=1,axis2=2)-1)/2,-1,1)))
    j=np.argsort(ang)[-5:][::-1]
    out[name+'_halfsecond_rotation']={'p50_p95_max_deg':np.percentile(ang,[50,95,100]).tolist(),'worst':[{'t_s':float(t[inds[k]]),'angle_deg':float(ang[k])} for k in j]}
(dest/'sampling_comparison.json').write_text(json.dumps(out,indent=2))
fig,axs=plt.subplots(2,1,figsize=(12,7))
for k,label in [('old_depth_relative_error','Old: 10fps / KF14'),('new_depth_relative_error','New: 2fps / KF1')]:axs[0].plot([x['video_time_s'] for x in rows],[x[k] for x in rows],'.-',label=label,lw=.8)
axs[0].set_ylabel('Relative depth disagreement');axs[0].set_title('Matching video pairs, ~1s apart (no ground-truth claim)');axs[0].legend()
nc=np.load(r/'cameras.npz');P=nc['camera_to_world'];tt=nc['time_seconds'];rel=np.einsum('nji,njk->nik',P[:-1,:3,:3],P[1:,:3,:3]);angle=np.rad2deg(np.arccos(np.clip((np.trace(rel,axis1=1,axis2=2)-1)/2,-1,1)))
axs[1].plot(tt[:-1],angle,lw=.6);axs[1].set_xlabel('Video seconds');axs[1].set_ylabel('Rotation / ~0.5s (degrees)');axs[1].set_title('New predicted adjacent rotation')
fig.tight_layout();fig.savefig(dest/'sampling_comparison.png',dpi=130);plt.close(fig)
print(json.dumps({k:v for k,v in out.items() if k!='pairs'}))
