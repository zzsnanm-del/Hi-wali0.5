"""Plan a collision-checked Go2 execution path on actually observed floor.

DualMap supplies semantic target and original path. This executor accounts for
the Go2 footprint on RGB-D geometry; it never reads the simulator scene model.
"""
import heapq
import math
import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt


def plan_observed(points,start,bounds,resolution=.08):
    points=np.asarray(points);start=np.asarray(start)[:2];bounds=np.asarray(bounds)
    if len(points)<100:raise ValueError('请先扫描更多地面，再进行导航')
    lo=np.minimum(points[:,:2].min(axis=0),start)-.6
    hi=np.maximum(points[:,:2].max(axis=0),start)+.6
    shape=np.ceil((hi-lo)/resolution).astype(int)+1
    if np.prod(shape)>500000:raise ValueError('Observed navigation area exceeds bounded grid')
    def cell(p):return tuple(np.floor((np.asarray(p)[:2]-lo)/resolution).astype(int))
    floor=np.zeros(tuple(shape),bool);obstacles=np.zeros_like(floor)
    for mask,grid in (((points[:,2]>-.06)&(points[:,2]<.10),floor),
                      ((points[:,2]>.14)&(points[:,2]<1.0),obstacles)):
        ij=np.floor((points[mask,:2]-lo)/resolution).astype(int)
        grid[ij[:,0],ij[:,1]]=True
    # Small dilation closes pixel/voxel sampling holes, not whole unseen rooms.
    floor=binary_dilation(floor,iterations=2)
    clearance=distance_transform_edt(~obstacles)*resolution
    traversable=floor&(clearance>.43)
    origin=cell(start)
    # The robot's starting support area is directly occupied by its own body.
    xx,yy=np.indices(shape);start_disk=(xx-origin[0])**2+(yy-origin[1])**2<(.48/resolution)**2
    traversable|=start_disk&(clearance>.30)
    traversable[origin]=True
    centers=lo+(np.stack([xx,yy],axis=-1)+.5)*resolution
    delta=np.maximum(np.maximum(bounds[0,:2]-centers,centers-bounds[1,:2]),0)
    box_distance=np.linalg.norm(delta,axis=-1)
    candidates=traversable&(box_distance>.52)&(box_distance<.95)
    if not candidates.any():raise ValueError('目标附近尚无足够的已扫描可通行地面，请补扫')
    directions=[(a,b) for a in (-1,0,1) for b in (-1,0,1) if a or b]
    costs={origin:0.};previous={};heap=[(0.,origin)];end=None
    while heap:
        cost,p=heapq.heappop(heap)
        if cost>costs[p]+1e-8:continue
        if candidates[p]:end=p;break
        for dx,dy in directions:
            q=(p[0]+dx,p[1]+dy)
            if not(0<=q[0]<shape[0] and 0<=q[1]<shape[1]) or not traversable[q]:continue
            if dx and dy and (not traversable[p[0]+dx,p[1]] or not traversable[p[0],p[1]+dy]):continue
            step=resolution*math.hypot(dx,dy)*(1.+.08/max(clearance[q],.08))
            candidate=cost+step
            if candidate<costs.get(q,float('inf')):
                costs[q]=candidate;previous[q]=p;heapq.heappush(heap,(candidate,q))
    if end is None:raise ValueError('扫描地面未连通到目标，请补扫通路')
    route=[end]
    while route[-1]!=origin:route.append(previous[route[-1]])
    route.reverse();path=lo+(np.asarray(route)+.5)*resolution;path[0]=start
    if len(path)<2:path=np.vstack([start,path[-1]])
    # Preserve collision-checked grid steps. Follower uses short lookahead.
    return path,dict(source='observed RGB-D floor + Go2 footprint',resolution_m=resolution,
        clearance_m=.43,observed_points=len(points),visited_cells=len(costs),target_standoff_m=float(box_distance[end]))
