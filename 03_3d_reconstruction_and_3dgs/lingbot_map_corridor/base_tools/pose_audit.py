"""Data-driven c2w/w2c convention check using adjacent saved RGB-D frames."""
from pathlib import Path
import json
import cv2
import numpy as np

r = Path('/output')
files = sorted((r/'predictions').glob('frame_*.npz'))
manifest = json.loads((r/'run_manifest.json').read_text())
sample_fps = manifest['sample_fps']
scores = {mode: [] for mode in ['saved_as_c2w', 'saved_as_w2c']}
for i in range(0, len(files)-10, max(1, round(sample_fps*5))):
    with np.load(files[i]) as f:
        depth_i=f['depth'].squeeze(); rgb_i=f['images']; E_i=f['extrinsic']; K_i=f['intrinsic']; conf_i=f['depth_conf']
    h,w=depth_i.shape
    yy,xx=np.mgrid[4:h-4:8,4:w-4:8]
    d=depth_i[yy,xx].reshape(-1)
    uv1=np.stack([xx.ravel(),yy.ravel(),np.ones(xx.size)],axis=1)
    cam=(uv1@np.linalg.inv(K_i).T)*d[:,None]
    color=rgb_i[yy,xx].reshape(-1,3).astype(float)
    valid_i=(d>0)&np.isfinite(d)&(conf_i[yy,xx].ravel()>=2)
    for gap in [2,10]:
        j=i+gap
        with np.load(files[j]) as f:
            depth_j=f['depth'].squeeze();rgb_j=f['images'];E_j=f['extrinsic'];K_j=f['intrinsic'];conf_j=f['depth_conf']
        for mode in scores:
            if mode=='saved_as_c2w':
                world=cam@E_i[:3,:3].T+E_i[:3,3]
                target=(world-E_j[:3,3])@E_j[:3,:3]
            else:
                world=(cam-E_i[:3,3])@E_i[:3,:3]
                target=world@E_j[:3,:3].T+E_j[:3,3]
            projected=target@K_j.T
            uv=projected[:,:2]/projected[:,2:3]
            x,y=uv.T
            valid=valid_i&(target[:,2]>0)&(x>=1)&(x<w-2)&(y>=1)&(y<h-2)
            mx=x.astype(np.float32).reshape(1,-1);my=y.astype(np.float32).reshape(1,-1)
            observed_depth=cv2.remap(depth_j,mx,my,cv2.INTER_LINEAR).ravel()
            observed_conf=cv2.remap(conf_j,mx,my,cv2.INTER_LINEAR).ravel()
            observed_rgb=cv2.remap(rgb_j,mx,my,cv2.INTER_LINEAR).reshape(-1,3).astype(float)
            valid&=(observed_depth>0)&np.isfinite(observed_depth)&(observed_conf>=2)
            if valid.sum()<100:continue
            rel=np.abs(target[valid,2]-observed_depth[valid])/observed_depth[valid]
            # Do not let occlusions dominate RGB consistency.
            rgb_error=np.mean(np.abs(color[valid]-observed_rgb[valid]),axis=1)/255
            visible=rel<.1
            scores[mode].append({'i':i,'j':j,'valid':int(valid.sum()),'depth_relative_median':float(np.median(rel)),
                'rgb_absolute_median':float(np.median(rgb_error)),
                'rgb_visible_median':float(np.median(rgb_error[visible])) if visible.sum()>50 else None})
summary={}
for mode, rows in scores.items():
    summary[mode]={'pairs':len(rows),
        'median_pair_depth_relative_error':float(np.median([a['depth_relative_median'] for a in rows])),
        'median_pair_rgb_error':float(np.median([a['rgb_absolute_median'] for a in rows])),
        'median_pair_visible_rgb_error':float(np.median([a['rgb_visible_median'] for a in rows if a['rgb_visible_median'] is not None]))}
out={'summary':summary,'pairs':scores,'limitations':'Relative temporal consistency only; no absolute geometry or metric ground truth. Both interpretations are tested; raw predictions unchanged.'}
(r/'pose_convention_audit.json').write_text(json.dumps(out,indent=2))
print(json.dumps(summary,indent=2))
