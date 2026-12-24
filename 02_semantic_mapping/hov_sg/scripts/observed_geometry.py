"""Display-only RGB-D preview, copied from our isolated DualMap integration.
Native HOV-SG semantic mapping is unchanged.
"""
import numpy as np


class ObservedGeometry:
    def __init__(self,voxel=.02,limit=600000,stride=2):
        self.voxel=voxel;self.limit=limit;self.stride=stride;self.budget_merges=0
        self.points=np.zeros((0,3),np.float32);self.colors=np.zeros((0,3),np.uint8)
        self.weights=np.zeros(0,np.float32);self.frames=0;self.lookup={}
        self.free_misses=np.zeros(0,np.uint8);self.removed_points=0

    def _merge_for_budget(self):
        """Coarsen the full preview instead of rejecting newly scanned space.

        Source RGB-D and native HOV-SG mapping resolution are unaffected.
        This runs in the preview worker, outside sensor/control processing.
        """
        self.voxel*=1.25;self.budget_merges+=1
        if not len(self.points):return
        keys,inverse=np.unique(np.floor(self.points/self.voxel).astype(np.int32),axis=0,return_inverse=True)
        total=np.bincount(inverse,weights=self.weights,minlength=len(keys))
        self.points=np.stack([np.bincount(inverse,weights=self.points[:,i]*self.weights,minlength=len(keys))/total for i in range(3)],axis=1).astype(np.float32)
        self.colors=np.clip(np.stack([np.bincount(inverse,weights=self.colors[:,i]*self.weights,minlength=len(keys))/total for i in range(3)],axis=1),0,255).astype(np.uint8)
        self.weights=np.minimum(total,16).astype(np.float32);self.free_misses=np.zeros(len(keys),np.uint8)
        self.lookup={tuple(key):i for i,key in enumerate(np.floor(self.points/self.voxel).astype(np.int32))}

    def _frame_voxels(self,xyz,colors):
        keys,inverse=np.unique(np.floor(xyz/self.voxel).astype(np.int32),axis=0,return_inverse=True)
        count=np.bincount(inverse,minlength=len(keys))
        points=np.stack([np.bincount(inverse,weights=xyz[:,i],minlength=len(keys))/count for i in range(3)],axis=1) if len(keys) else np.zeros((0,3))
        color=np.stack([np.bincount(inverse,weights=colors[:,i],minlength=len(keys))/count for i in range(3)],axis=1) if len(keys) else np.zeros((0,3))
        return keys,points,color

    def clear_observed_free_space(self,depth,pose,intrinsics):
        if not len(self.points):return
        camera=(self.points-pose[:3,3])@pose[:3,:3]
        indices=np.flatnonzero((camera[:,2]>.30)&(camera[:,2]<6.))
        if not len(indices):return
        xyz=camera[indices];z=xyz[:,2]
        u=np.rint(intrinsics[0,0]*xyz[:,0]/z+intrinsics[0,2]).astype(int)
        v=np.rint(intrinsics[1,1]*xyz[:,1]/z+intrinsics[1,2]).astype(int)
        inside=(u>=0)&(u<depth.shape[1])&(v>=0)&(v<depth.shape[0])
        indices=indices[inside];z=z[inside];observed=depth[v[inside],u[inside]]
        valid=np.isfinite(observed)&(observed>.30)&(observed<6.)
        indices=indices[valid];z=z[valid];observed=observed[valid]
        free=observed>z+max(.15,self.voxel*2)
        self.free_misses[indices[~free]]=0
        self.free_misses[indices[free]]=np.minimum(self.free_misses[indices[free]]+1,3)
        keep=self.free_misses<2
        if not keep.all():
            self.removed_points+=int((~keep).sum())
            self.points=self.points[keep];self.colors=self.colors[keep]
            self.weights=self.weights[keep];self.free_misses=self.free_misses[keep]
            self.lookup={tuple(key):i for i,key in enumerate(np.floor(self.points/self.voxel).astype(np.int32))}

    def add(self,rgb,depth,pose,intrinsics):
        self.clear_observed_free_space(depth,pose,intrinsics)
        step=self.stride
        v,u=np.mgrid[0:depth.shape[0]:step,0:depth.shape[1]:step];z=depth[::step,::step]
        valid=np.isfinite(z)&(z>.30)&(z<6.)
        z=z[valid];u=u[valid];v=v[valid];k=intrinsics
        camera=np.c_[(u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z]
        xyz=camera@pose[:3,:3].T+pose[:3,3]
        good=(xyz[:,2]>-.08)&(xyz[:,2]<2.7)
        xyz=xyz[good];colors=rgb[::step,::step][valid][good]
        keys,points,frame_colors=self._frame_voxels(xyz,colors)
        while len(self.points)+sum(tuple(k) not in self.lookup for k in keys)>self.limit:
            self._merge_for_budget()
            keys,points,frame_colors=self._frame_voxels(xyz,colors)
        colors=frame_colors
        previous=len(self.points);new=[];old=[];source=[]
        for i,key in enumerate(map(tuple,keys)):
            index=self.lookup.get(key)
            if index is None:
                self.lookup[key]=previous+len(new);new.append(i)
            else:old.append(index);source.append(i)
        if old:
            old=np.asarray(old);source=np.asarray(source);weight=np.minimum(self.weights[old],15.)[:,None]
            self.points[old]=(self.points[old]*weight+points[source])/(weight+1)
            self.colors[old]=np.clip((self.colors[old]*weight+colors[source])/(weight+1),0,255).astype(np.uint8)
            self.weights[old]=np.minimum(self.weights[old]+1,16)
        if new:
            self.points=np.concatenate([self.points,points[new].astype(np.float32)])
            self.colors=np.concatenate([self.colors,colors[new].astype(np.uint8)])
            self.weights=np.concatenate([self.weights,np.ones(len(new),np.float32)])
            self.free_misses=np.concatenate([self.free_misses,np.zeros(len(new),np.uint8)])
        self.frames+=1

    def save(self,path):
        temporary=path.with_name('geometry.tmp.npz')
        np.savez_compressed(temporary,points=self.points,colors=self.colors,frames=self.frames,
                            weights=self.weights,voxel_m=self.voxel,stride=self.stride,limit=self.limit,budget_merges=self.budget_merges,
                            free_misses=self.free_misses,removed_points=self.removed_points)
        temporary.replace(path)

    def load(self,path):
        with np.load(path,allow_pickle=False) as data:
            points=data['points'];colors=data['colors']
            if points.ndim!=2 or points.shape[1]!=3 or colors.shape!=points.shape or not np.isfinite(points).all():
                raise ValueError('Invalid observed geometry')
            self.points=points.astype(np.float32);self.colors=colors.astype(np.uint8)
            self.frames=int(data['frames']);self.voxel=float(data['voxel_m']);self.budget_merges=int(data['budget_merges']) if 'budget_merges' in data else 0
            self.weights=data['weights'].astype(np.float32) if 'weights' in data else np.ones(len(points),np.float32)
            self.stride=int(data['stride']) if 'stride' in data else 4
            self.limit=int(data['limit']) if 'limit' in data else max(600000,len(points))
            self.free_misses=data['free_misses'].astype(np.uint8) if 'free_misses' in data else np.zeros(len(points),np.uint8)
            self.removed_points=int(data['removed_points']) if 'removed_points' in data else 0
            self.lookup={tuple(key):i for i,key in enumerate(np.floor(self.points/self.voxel).astype(np.int32))}
