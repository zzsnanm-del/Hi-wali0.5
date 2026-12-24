"""Display-only point tiles: stable selection, local float16, changed tiles only."""
import hashlib
import numpy as np
class PointTiles:
 def __init__(self,server,size=1.5):
  self.server=server;self.size=size;self.tiles={};self.stats={}
 def forget(self):self.tiles={}
 def update(self,points,colors,display):
  valid=(points[:,2]>=display['min_height'])&(points[:,2]<=display['max_height']);points=points[valid];colors=colors[valid]
  limit=int(display['max_points'])
  if len(points)>limit:
   q=np.floor(points/.02).astype(np.int64)
   rank=((q[:,0]*73856093)^(q[:,1]*19349663)^(q[:,2]*83492791)).astype(np.uint64)
   rank^=rank>>np.uint64(33);rank*=np.uint64(0xff51afd7ed558ccd);rank^=rank>>np.uint64(33)
   take=np.sort(np.argpartition(rank,limit-1)[:limit]);points=points[take];colors=colors[take]
  rgb=np.clip(colors*255,0,255).astype(np.uint8) if colors.dtype.kind=='f' else colors.astype(np.uint8)
  keys=np.floor(points/self.size).astype(np.int32);order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]));keys=keys[order];points=points[order];rgb=rgb[order]
  cuts=np.r_[0,np.flatnonzero(np.any(keys[1:]!=keys[:-1],axis=1))+1,len(keys)] if len(keys) else [0]
  live=set();changed=0;payload=0
  for a,b in zip(cuts[:-1],cuts[1:]):
   key=tuple(int(v) for v in keys[a]);live.add(key);origin=np.asarray(key)*self.size
   local=(points[a:b]-origin).astype(np.float16);color=rgb[a:b]
   digest=hashlib.blake2b(local.tobytes()+color.tobytes(),digest_size=12).digest();old=self.tiles.get(key)
   if old is None or old[0]!=digest:
    if old is None:
     path='/map/tiles/'+'_'.join(map(str,key));handle=self.server.scene.add_point_cloud(path,points=local,colors=color,position=origin,point_size=display['point_size'],point_shape=display['point_shape'],precision='float16',point_shading='flat')
    else:
     handle=old[1];handle.points=local;handle.colors=color
    self.tiles[key]=(digest,handle);changed+=1;payload+=local.nbytes+color.nbytes
   handle=self.tiles[key][1]
   handle.point_size=display['point_size'];handle.point_shape=display['point_shape']
  for key in set(self.tiles)-live:self.tiles.pop(key)[1].remove()
  self.stats=dict(active_tiles=len(live),changed_tiles=changed,raw_changed_bytes=payload,displayed_points=len(points))
  return len(points)
