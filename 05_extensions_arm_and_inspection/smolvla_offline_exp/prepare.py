from pathlib import Path
import numpy as np,cv2,pyarrow.parquet as pq,json
d=Path.home()/'nero_vla/data/lerobot/nero_color_sort_156_20261123'
rows=pq.read_table(d/'meta/episodes').to_pylist()
rows=sorted(rows,key=lambda r:r['episode_index'])
def file(r,k,ext):return d/k/('chunk-%03d'%r[k+'/chunk_index'])/('file-%03d.'%r[k+'/file_index']+ext)
xs=[];ys=[];images=[];tasks=[];ids=[]
for r in rows[:8]:
 ep=r['episode_index']
 tab=pq.read_table(file(r,'data','parquet'),filters=[('episode_index','=',ep)])
 assert len(tab)==r['length']
 mat=lambda k:np.stack(tab[k].to_numpy()).astype('float32')
 x,y=mat('observation.state'),mat('action')
 ix=np.linspace(10,len(x)-55,8,dtype=int)
 frames=[]
 for name in ['external','wrist']:
  k='videos/observation.images.'+name
  cap=cv2.VideoCapture(str(file(r,k,'mp4')))
  assert cap.isOpened(),k
  cam=[]
  for i in ix:
   j=round(r[k+'/from_timestamp']*30)+int(i)
   cap.set(cv2.CAP_PROP_POS_FRAMES,j)
   ok,im=cap.read()
   assert ok and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-1-j)<2,(name,j)
   h,w=im.shape[:2];im=cv2.resize(im,(256,round(256*h/w)),interpolation=cv2.INTER_AREA)
   out=np.zeros((256,256,3),np.uint8);off=(256-len(im))//2
   out[off:off+len(im)]=im[:,:,::-1];cam.append(out)
  cap.release();frames.append(cam)
 for j,i in enumerate(ix):
  ids.append(ep);xs.append(x[i]);ys.append(y[i:i+50]);tasks.append(r['tasks'][0]);images.append([cam[j] for cam in frames])
 print('episode',ep,len(x),flush=True)
np.savez('subset.npz',x=xs,y=ys,images=images,tasks=tasks,ids=ids)
print('saved',len(xs),len(set(tasks)),np.mean(np.abs(np.array(xs)-np.array(ys)[:,0]),axis=0))
