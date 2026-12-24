"""3DGS 高斯基元空间伪影筛选核心算法（基于协方差 3σ 椭球与建筑结构平面约束）。

核心思路：
  1. open_ply     : 通过 numpy.memmap 零拷贝解析二进制小端 PLY 高斯基元（498,380 基元）；
  2. get_geometry : 将高斯基元坐标旋至建筑主轴系 FRAME，并由对数尺度 exp(scale) 与四元数还原
                    3D 椭球主轴与不透明度 alpha = sigmoid(opacity)；
  3. 伪影判定     : 结合墙面/楼板拟合平面（WALL_X / HORIZ / WALL_Z）与通道范围 PASSAGES，
                    依据 3σ 椭球越界/穿墙特征筛出疑似浮空或跨墙伪影（约 8,079 个，占 1.62%），
                    生成删除版、沿法向定向压缩版（保持协方差正定）及可视化对照版。
"""
from pathlib import Path
from dataclasses import dataclass
import os
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.ndimage import (binary_closing,binary_dilation,binary_fill_holes,
                           distance_transform_edt,label,maximum_filter,minimum_filter)
from scipy.special import expit,ndtri
from scipy.stats import qmc

SRC=Path(os.environ.get('GS_INPUT','1122_3dgs_30000.ply'))
OUT=Path(os.environ.get('GS_OUTPUT','output'))
# The automatically measured architectural basis from the preceding structural
# pass, reused with the original scene hash. Columns: x, down, z.
basis=np.array([[.98620,-.00679,-.16530],[.00690,.99998,.00030],[.16530,-.00148,.98620]])
u,_,v=np.linalg.svd(basis)
FRAME=u@v
LO=np.array([-5.7,-2.7,-6.8])
HI=np.array([4.9,1.6,4.3])
H=.10
XZ=np.array([0,2])
CROSS=np.array([[0,1,0],[1,1,1],[0,1,0]],bool)

def open_ply(path):
    hdr=[]
    with path.open('rb') as f:
        for _ in range(400):
            line=f.readline()
            if not line: raise ValueError('No end_header')
            hdr.append(line)
            if line.strip()==b'end_header': break
        start=f.tell()
    assert hdr[1]==b'format binary_little_endian 1.0\n'
    elements=[line.split() for line in hdr if line.startswith(b'element ')]
    assert len(elements)==1 and elements[0][1]==b'vertex'
    props=[line.split() for line in hdr if line.startswith(b'property ')]
    assert all(x[1]==b'float' for x in props)
    dt=np.dtype([(x[2].decode(),'<f4') for x in props])
    n=int(elements[0][2])
    assert path.stat().st_size==start+n*dt.itemsize
    return hdr,np.memmap(path,mode='r',dtype=dt,shape=n,offset=start)

def fields(rows, names):
    return np.column_stack([rows[name] for name in names]).astype(float)

def get_geometry(rows):
    xyz=fields(rows,('x','y','z'))@FRAME
    scale=np.exp(fields(rows,[f'scale_{i}' for i in range(3)]))
    axes=FRAME.T@Rotation.from_quat(fields(rows,[f'rot_{i}' for i in (1,2,3,0)])).as_matrix()
    alpha=expit(rows['opacity'].astype(float))
    return xyz,scale,axes,alpha

def cell(p, dims):
    return np.floor((p[...,dims]-LO[dims])/H).astype(np.int32)

def shape(dims):
    return np.ceil((HI[dims]-LO[dims])/H).astype(int)

def counts(p,dims):
    dims=np.asarray(dims); s=shape(dims); bins=cell(p,dims)
    g=np.all((bins>=0)&(bins<s),axis=-1)
    rows=np.ravel_multi_index(bins[g].T,s)
    return np.bincount(rows,minlength=np.prod(s)).reshape(s)

def read_grid(grid,idx,default=0):
    g=np.all((idx>=0)&(idx<np.array(grid.shape)),axis=-1)
    ret=np.full(idx.shape[:-1],default,dtype=grid.dtype)
    ret[g]=grid[tuple(idx[g].T)]
    return ret

@dataclass
class Surface:
    dim:int
    coeff:tuple
    def __post_init__(self):
        self.dims=np.array([i for i in range(3) if i!=self.dim])
        self.normal=np.eye(3)[self.dim]
        self.normal[self.dims]=-np.array(self.coeff[:2])
        self.normal/=np.linalg.norm(self.normal)

    def offset(self,p):
        f,g,c=self.coeff
        return p[...,self.dim]-(p[...,self.dims[0]]*f+p[...,self.dims[1]]*g+c)

ys=[(-.010,-.004,-.482),(-.001,.010,.290),(-.003,-.002,.515),(-.001,.003,-1.836)]
xs=[(.009,-.025,1.408),(-.003,-.034,-2.365),(-.005,-.045,-3.854),(.007,-.033,.794),
    (.019,-.040,3.636),(.005,-.034,-1.801),(-.021,-.004,1.599)]
zs=[(.038,.003,-5.804),(.038,-.011,3.080),(.037,-.010,-3.670),(.039,.004,-2.694),
    (.082,.040,.889),(.057,-.001,-5.532),(.028,.035,2.318)]
WALL_X=[Surface(0,a) for a in xs]
HORIZ=[Surface(1,a) for a in ys]
WALL_Z=[Surface(2,a) for a in zs]
SURFACES=WALL_X+HORIZ+WALL_Z
# Strongly supported wall spans from the preceding paired-wall measurements.
PASSAGES=[(WALL_X[1],WALL_X[5],-2.34,-1.16),
          (WALL_X[1],WALL_X[5],.63,1.38),
          (WALL_X[3],WALL_X[0],-3.87,-3.08),
          (WALL_X[3],WALL_X[0],-1.96,-1.13),
          (WALL_X[3],WALL_X[0],1.64,2.35),
          (WALL_Z[2],WALL_Z[3],.36,1.14)]

def surface_geometry(p,sc,r,a):
    ordered=np.sort(sc,axis=1)
    normal=r[np.arange(len(r)),:,np.argmin(sc,axis=1)]
    flat=(ordered[:,1]>2.5*ordered[:,0])&(ordered[:,2]<.14)&(a>.14)
    footprint=np.zeros(shape(XZ),bool)
    for sf in SURFACES:
        support=flat&(abs(normal@sf.normal)>.89)&(abs(sf.offset(p))<(.034 if sf.dim==1 else .043))
        sf.raw=counts(p[support],sf.dims)>=3
        sf.patch=binary_dilation(sf.raw,CROSS,iterations=1)
        footprint|=counts(p[support],XZ)>=3
    stable=counts(p[(a>.065)&(ordered[:,2]<.12)],[0,1,2])
    viable=(stable>=4).sum(axis=1)>=3
    combined=viable|footprint
    joined=binary_closing(combined,CROSS,iterations=2)|combined
    ids,n=label(joined,structure=np.ones((3,3)))
    size=np.bincount(ids.ravel(),minlength=n+1)
    inside=binary_fill_holes((ids>0)&(size[ids]>=13))
    border_dist=distance_transform_edt(~inside)*H
    observed=stable>=3
    ys=LO[1]+H*(.5+np.arange(stable.shape[1]))
    low=minimum_filter(np.min(np.where(observed,ys[None,:,None],np.inf),axis=1),size=5)
    high=maximum_filter(np.max(np.where(observed,ys[None,:,None],-np.inf),axis=1),size=5)
    local_layers=np.zeros(shape(XZ),int)
    for sf in HORIZ:
        local_layers+=binary_dilation(sf.raw,CROSS,iterations=3)
    valid=(local_layers>=2)&(high-low>.52)
    low=np.where(valid,low,-np.inf); high=np.where(valid,high,np.inf)
    return inside,border_dist,low,high,normal

def air_mask(q):
    floor=HORIZ[2].offset(q)<-.16
    ceil=HORIZ[0].offset(q)>.15
    out=np.zeros(q.shape[:-1],bool)
    for l,r,lo,hi in PASSAGES:
        t=2 if l.dim==0 else 0
        d1,d2=l.offset(q),r.offset(q)
        out|=(d1>.095)&(d2<-.095)&(q[...,t]>lo)&(q[...,t]<hi)
    return out&floor&ceil

def measure_coverage(p,sc,r,geometry):
    foot,dist,low,high,_=geometry
    unit=ndtri(qmc.Sobol(3,scramble=True,seed=11).random_base2(7))
    unit=unit[np.linalg.norm(unit,axis=1)<=3.]
    transform=r*sc[:,None,:]
    mass_out=np.empty(len(p)); air=np.empty(len(p)); horizontal=np.empty(len(p))
    max_gap=np.empty(len(p))
    for start in range(0,len(p),1800):
        sl=slice(start,start+1800)
        sample=p[sl,None,:]+np.einsum('nkj,sj->nsk',transform[sl],unit)
        ix=cell(sample,XZ)
        outside=read_grid(dist,ix,1.6)>.26
        vertical=(sample[...,1]<read_grid(low,ix,-np.inf)-.19)|(sample[...,1]>read_grid(high,ix,np.inf)+.19)
        mass_out[sl]=(outside|vertical).mean(axis=1)
        horizontal[sl]=outside.mean(axis=1)
        air[sl]=air_mask(sample).mean(axis=1)
        max_gap[sl]=read_grid(dist,ix,1.6).max(axis=1)
    return mass_out,air,horizontal,max_gap

def identify(p,sc,r,a):
    size=np.sort(sc,axis=1)
    longest=size[:,2]
    # A 3 sigma radius <0.21 cannot qualify for this scene's dominant extent tests.
    index=np.flatnonzero((longest>.070)&(a>.0025))
    geom=surface_geometry(p,sc,r,a)
    pc,ss,rr,aa,size=p[index],sc[index],r[index],a[index],size[index]
    low,mid,longest=size.T
    cov=(rr*ss[:,None,:]**2)@rr.swapaxes(1,2)
    outside,air,xy_out,maxgap=measure_coverage(pc,ss,rr,geom)
    alpha_area=aa*longest*mid
    thickness=np.zeros(len(index)); span=np.zeros(len(index)); extension=np.zeros(len(index))
    support=np.zeros(len(index),bool); broad_count=np.zeros(len(index),int)
    dirs=np.zeros((len(index),3))
    reference=geom[-1][index]
    for sf in SURFACES:
        d=sf.offset(pc)
        center_patch=read_grid(sf.patch,cell(pc,sf.dims))
        sd=np.sqrt(np.einsum('i,nij,j->n',sf.normal,cov,sf.normal))
        planar=(abs(reference@sf.normal)>.88)&(low/mid<.48)&(abs(d)<.078)&center_patch
        support |= planar
        # 3σ bound along the wall normal. A large tangent footprint alone is
        # expected for macroscopic surfaces and is not evidence of diffusion.
        nearby=(abs(d)<.16)&center_patch
        reach=3*sd-abs(d)
        diffuse=nearby&(reach>thickness)
        thickness=np.where(diffuse,reach,thickness)
        dirs[diffuse]=sf.normal
        # Test whether actual support extends much to either side of this
        # patch using the full covariance, including its tangential tilt.
        vector=(cov@sf.normal)/np.maximum(sd[:,None],1e-12)
        intercept=pc-np.clip(d/np.maximum(sd,1e-12),-3,3)[:,None]*vector
        actual_patch=read_grid(sf.patch,cell(intercept,sf.dims))
        cross=(abs(d)>.095)&(abs(d)<2.45*sd)&(sd>.070)&actual_patch
        broad_count+=cross
        span=np.maximum(span,np.where(cross,3*sd-abs(d),0.))
        extension=np.maximum(extension,np.where(nearby,3*sd,0.))
    outer=(outside>=.40)&(longest>.147)&((alpha_area>.00011)|(longest>.37))
    outer|=(outside>=.78)&(longest>.115)&(alpha_area>.00013)
    outer|=(outside>=.19)&(longest>.39)&(alpha_area>.00045)
    # Thin coherent building faces are allowed to trace their local wall/floor.
    # Large outside overlap still qualifies at the most substantial extents.
    outer &= (~support)|((outside>=.60)&(longest>.28)&(thickness>.095))
    intrude=(air>=.085)&(longest>.125)&((aa<.82)|(longest>.31))&(
         (alpha_area>.00016)|((longest>.21)&(longest/mid>7)))
    intrude &= (~support)|(thickness>.135)
    surface=(thickness>.158)&(longest>.145)&(
        (alpha_area>.00020)|((longest>.28)&(aa>.006)))&((~support)|(thickness>.235))
    spanning=(broad_count>=2)&(span>.11)&(longest>.255)&(alpha_area>.00036)
    spanning &= (~support)|(thickness>.18)
    # Very long needles can produce visible streaks even with a small transverse
    # area, but require an independently measured spill or crossing.
    needle=(longest>.205)&(longest/mid>12)&(aa>.014)&(
        (air>.047)|(outside>.25)|(span>.18))&(~support)
    picked=outer|intrude|surface|spanning|needle
    flags=np.column_stack([outer,intrude,surface,spanning,needle])
    print('screened',len(index),'eligible',picked.sum(),'flags exterior air normal multisurface needle',
          flags[picked].sum(axis=0),flush=True)
    print('largest eligible opacity/major sigma/mass outside/mass air P10 P50 P90:',
          np.round(np.percentile(np.column_stack([aa,longest,outside,air])[picked],[10,50,90],axis=0),3),flush=True)
    return index[picked],flags[picked],dirs[picked],thickness[picked],outside[picked],air[picked],support[picked]

def shrink_selected(sc,r,ids,flags,normal,thickness,external,air,planar):
    ss=sc[ids]
    local=r[ids]
    reduction_target=np.full(len(ids),np.inf)
    outer,corridor,surface,multi,needle=flags.T
    reduction_target=np.where(outer&~planar,np.where(external>.75,.089,.114),reduction_target)
    reduction_target=np.minimum(reduction_target,np.where((corridor|multi|needle)&~planar,.094,np.inf))
    upper=np.maximum(reduction_target[:,None],.19*ss)
    limited=np.minimum(ss,upper)
    cov=(local*limited[:,None,:]**2)@local.swapaxes(1,2)
    direction=(surface|planar)&(thickness>.117)
    sd=np.sqrt(np.maximum(np.einsum('ni,nij,nj->n',normal,cov,normal),1e-20))
    ratio=np.where(direction,np.clip(np.where(planar,.042,.040)/sd,.26,1),1.)
    A=np.eye(3)[None,:,:]-(1-ratio[:,None,None])*normal[:,:,None]*normal[:,None,:]
    cov=A@cov@A
    dy=np.max(abs(cov-(local*ss[:,None,:]**2)@local.swapaxes(1,2)),axis=(1,2))
    # The overlap evidence for pure surface cases specifies the local normal;
    # this catch covers axial-only entries with a degenerate directional fit.
    fallback=dy<1e-9
    if fallback.any():
        k=np.argmax(ss[fallback],axis=1)
        v=local[fallback][np.arange(fallback.sum()),:,k]
        A=np.eye(3)[None,:,:]-.41*v[:,:,None]*v[:,None,:]
        cov[fallback]=A@cov[fallback]@A
    value, rot=np.linalg.eigh(cov)
    assert np.isfinite(value).all() and (value>0).all()
    rot=FRAME@rot
    rot[:,:,-1]*=np.sign(np.linalg.det(rot))[:,None]
    return cov,np.sqrt(value),Rotation.from_matrix(rot).as_quat()

def run():
    from renders import render_all
    hdr,ply=open_ply(SRC)
    p,sc,r,a=get_geometry(ply)
    full=(r*sc[:,None,:]**2)@r.swapaxes(1,2)
    ids,flags,dirs,thickness,ext,air,planar=identify(p,sc,r,a)
    adjusted,axes,quat=shrink_selected(sc,r,ids,flags,dirs,thickness,ext,air,planar)
    repaired=full.copy()
    repaired[ids]=adjusted
    selected=np.zeros(len(p),bool); selected[ids]=True
    saved={'selected':selected,'ids':ids,'axes':axes,'quat':quat,'flags':flags,'planar':planar,
           'ext':ext,'thickness':thickness,'air':air}
    np.savez('selection.npz',**saved)
    render_all(ply,p,full,repaired,a,FRAME,selected)
if __name__=='__main__':
    run()
