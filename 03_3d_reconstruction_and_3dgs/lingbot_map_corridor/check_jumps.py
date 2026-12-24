"""Independent image-feature check at largest saved-pose discontinuities."""
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import cv2,json,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
r=Path('/output');d=r/'diagnostics';c=np.load(r/'cameras.npz');T=c['camera_to_world'];times=c['time_seconds'];K=c['intrinsic']
fig,axs=plt.subplots(3,2,figsize=(12,10));result=[]
for row,i in enumerate([3370,3424,3603]):
    f=np.load(r/f'predictions/frame_{i:06d}.npz');g=np.load(r/f'predictions/frame_{i+1:06d}.npz')
    a=f['images'];b=g['images'];orb=cv2.ORB_create(nfeatures=2500)
    ka,da=orb.detectAndCompute(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),None);kb,db=orb.detectAndCompute(cv2.cvtColor(b,cv2.COLOR_RGB2GRAY),None)
    matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(da,db,k=2)
    matches=[m for m,n in matches if m.distance<.75*n.distance]
    uv=np.float32([ka[m.queryIdx].pt for m in matches]);vv=np.float32([kb[m.trainIdx].pt for m in matches])
    H,mask=cv2.findHomography(uv,vv,cv2.RANSAC,3);inl=mask.ravel().astype(bool)
    uv=uv[inl];vv=vv[inl];xy=np.rint(uv).astype(int);depth=f['depth'].squeeze()[xy[:,1],xy[:,0]]
    pc=(np.c_[uv,np.ones(len(uv))]@np.linalg.inv(K[i]).T)*depth[:,None]
    ok,rot,trans,good=cv2.solvePnPRansac(pc.astype('f4'),vv,K[i+1],None,iterationsCount=500,reprojectionError=3,flags=cv2.SOLVEPNP_EPNP)
    P=T[i+1,:3,:3].T@T[i,:3,:3];angle=float(np.rad2deg(np.arccos(np.clip((np.trace(P)-1)/2,-1,1))))
    anglep=float(np.rad2deg(np.linalg.norm(rot))) if ok else None
    result.append({'frame_i':i,'time_s':float(times[i]),'time_gap_s':float(times[i+1]-times[i]),'pose_rotation_deg':angle,'matched_homography_inliers':int(inl.sum()),'median_feature_displacement_px':float(np.median(np.linalg.norm(uv-vv,axis=1))),'pnp_rotation_deg':anglep,'pnp_inliers':int(len(good)) if ok else 0})
    for col,(img,idx) in enumerate([(a,i),(b,i+1)]):axs[row,col].imshow(img);axs[row,col].axis('off');axs[row,col].set_title(f'frame {idx} | {times[idx]:.2f}s')
fig.suptitle('Adjacent input images at largest predicted pose jumps (0.100s apart)');fig.tight_layout();fig.savefig(d/'adjacent_pose_jumps.jpg',dpi=140)
(d/'adjacent_pose_jumps.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
