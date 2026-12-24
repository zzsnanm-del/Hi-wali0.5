"""All-pixel RGB-D export with bounded-memory voxel reduction on disk.

Native LingBot predictions remain unchanged. No scale/gravity correction or
architectural completion. Temporary aggregates are removed after validation.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from pathlib import Path
import sys,json,hashlib,shutil,time
import numpy as np
sys.path.insert(0,'/source')
from lingbot_map.utils.geometry import unproject_depth_map_to_point_map

ROOT=Path('/output');DEST=ROOT/'exports';PARTS=32;BATCH=2_000_000;CONF=1.5
REC=np.dtype([('key','<u8')]+[(f,'<f8') for f in ['x','y','z','red','green','blue','confidence']]+[('count','<u8')])
VERT=np.dtype([('x','<f4'),('y','<f4'),('z','<f4'),('red','u1'),('green','u1'),('blue','u1'),('confidence','<f4'),('observation_count','<u4')])

def main():
    DEST.mkdir(exist_ok=True);target=DEST/'corridor_dense_fused.ply'
    if target.exists():raise FileExistsError(target)
    tmp=DEST/'_fusion_work';tmp.mkdir(exist_ok=False);started=time.monotonic()
    m=json.loads((ROOT/'run_manifest.json').read_text());qa=json.loads((ROOT/'quality_check.json').read_text())
    assert m['saved_extrinsic_convention']=='w2c'
    files=sorted((ROOT/'predictions').glob('frame_*.npz'));assert len(files)==m['frame_count']
    voxel=qa['sampled_depth_percentiles_1_50_99'][1]*.002;assert np.isfinite(voxel) and voxel>0
    pp=[];cc=[];ff=[];pending=0;total=0;candidates=0;flush_count=0
    bounds=np.array([[np.inf]*3,[-np.inf]*3])
    def flush():
        nonlocal pending,flush_count
        if not pending:return
        xyz=np.concatenate(pp);rgb=np.concatenate(cc);conf=np.concatenate(ff)
        grid=np.floor(xyz.astype(np.float64)/voxel).astype(np.int64)+(1<<20)
        if grid.min()<0 or grid.max()>=(1<<21):raise ValueError('Signed voxel range exceeded; do not wrap coordinates')
        key=grid[:,0].astype(np.uint64)|(grid[:,1].astype(np.uint64)<<np.uint64(21))|(grid[:,2].astype(np.uint64)<<np.uint64(42))
        unique,inv,count=np.unique(key,return_inverse=True,return_counts=True)
        rec=np.empty(len(unique),dtype=REC);rec['key']=unique;rec['count']=count
        for i,name in enumerate(['x','y','z']):rec[name]=np.bincount(inv,weights=xyz[:,i],minlength=len(unique))
        for i,name in enumerate(['red','green','blue']):rec[name]=np.bincount(inv,weights=rgb[:,i],minlength=len(unique))
        rec['confidence']=np.bincount(inv,weights=conf,minlength=len(unique))
        group=(unique%PARTS).astype(np.int32);order=np.argsort(group,kind='stable');sorted_group=group[order]
        for part in range(PARTS):
            lo=np.searchsorted(sorted_group,part);hi=np.searchsorted(sorted_group,part+1)
            if hi>lo:
                with (tmp/f'part_{part:02d}.bin').open('ab') as out:rec[order[lo:hi]].tofile(out)
        pp.clear();cc.clear();ff.clear();pending=0;flush_count+=1
    for i,path in enumerate(files):
        with np.load(path) as f:
            depth=f['depth'];conf=f['depth_conf'].reshape(-1)
            p=unproject_depth_map_to_point_map(depth[None],f['extrinsic'][None],f['intrinsic'][None])[0].reshape(-1,3)
            rgb=f['images'].reshape(-1,3);d=depth.reshape(-1);candidates+=len(p)
            good=np.isfinite(p).all(1)&np.isfinite(conf)&np.isfinite(d)&(d>0)&(conf>=CONF)
            p=p[good].astype(np.float32);rgb=rgb[good];conf=conf[good].astype(np.float32)
            if len(p):
                bounds[0]=np.minimum(bounds[0],p.min(0));bounds[1]=np.maximum(bounds[1],p.max(0))
                pp.append(p);cc.append(rgb);ff.append(conf);pending+=len(p);total+=len(p)
            if pending>=BATCH:flush()
        if i%200==0:print('DENSE_UNPROJECT',i,'/',len(files),'accepted_pixels',total,flush=True)
    flush();assert total>0
    count_vertices=0;count_observations=0;vertex_temp=tmp/'vertices.bin'
    with vertex_temp.open('wb') as out:
        for part in range(PARTS):
            path=tmp/f'part_{part:02d}.bin'
            if not path.exists():continue
            rec=np.fromfile(path,dtype=REC);unique,inv=np.unique(rec['key'],return_inverse=True)
            counts=np.zeros(len(unique),np.uint64);np.add.at(counts,inv,rec['count'])
            assert counts.max()<=np.iinfo(np.uint32).max
            vertices=np.empty(len(unique),dtype=VERT)
            for name in ['x','y','z','red','green','blue','confidence']:
                values=np.bincount(inv,weights=rec[name],minlength=len(unique))/counts
                vertices[name]=np.clip(np.rint(values),0,255).astype(np.uint8) if name in ['red','green','blue'] else values
            vertices['observation_count']=counts
            assert all(np.isfinite(vertices[name]).all() for name in ['x','y','z','confidence'])
            # A fused centroid must remain inside the source voxel.
            for axis,name in enumerate(['x','y','z']):
                packed=((unique>>np.uint64(axis*21))&np.uint64((1<<21)-1)).astype(np.int64)-(1<<20)
                offset=vertices[name].astype(np.float64)/voxel-packed
                assert offset.min()>-.01 and offset.max()<1.01
            vertices.tofile(out);count_vertices+=len(vertices);count_observations+=int(counts.sum())
            del rec,unique,inv,vertices,counts;path.unlink()
            print('MERGED_PART',part+1,'/',PARTS,'vertices',count_vertices,flush=True)
    assert count_observations==total
    header=('ply\nformat binary_little_endian 1.0\ncomment LingBot-Map corridor all-pixel RGB-D voxel fusion\n'
        'comment Uncalibrated source coordinates; not a triangle mesh\n'
        f'element vertex {count_vertices}\nproperty float x\nproperty float y\nproperty float z\n'
        'property uchar red\nproperty uchar green\nproperty uchar blue\nproperty float confidence\nproperty uint observation_count\nend_header\n').encode()
    partial=target.with_suffix('.ply.partial')
    with partial.open('wb') as out:
        out.write(header)
        with vertex_temp.open('rb') as stream:shutil.copyfileobj(stream,out,8*1024*1024)
    assert partial.stat().st_size==len(header)+count_vertices*VERT.itemsize
    read=np.memmap(partial,mode='r',dtype=VERT,offset=len(header),shape=(count_vertices,))
    assert int(read['observation_count'].sum())==total;del read
    h=hashlib.sha256()
    with partial.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    partial.rename(target);vertex_temp.unlink();tmp.rmdir()
    result={'asset':target.name,'vertices':count_vertices,'bytes':target.stat().st_size,'sha256':h.hexdigest(),
        'source_frames':len(files),'pixel_stride':1,'pixel_candidates':candidates,'accepted_observations':total,
        'confidence_min':CONF,'voxel_source_units':float(voxel),'voxel_policy':'.002 x median sampled predicted depth',
        'fusion':'weighted by accepted pixel counts; XYZ/RGB/confidence mean per occupied voxel, no low-observation voxel rejection',
        'source_bounds':bounds.tolist(),'ply_header_bytes':len(header),'vertex_stride_bytes':VERT.itemsize,
        'saved_extrinsic_convention':'w2c','gravity_aligned':False,'metric_scale_calibrated':False,
        'source_predictions_unchanged':True,'temporary_aggregate_files_removed':True,
        'checks':{'all_retained_observations_accounted_for':True,'finite_centroids':True,'centroids_inside_source_voxels':True,'binary_size_and_readback':True},
        'elapsed_seconds':time.monotonic()-started}
    (DEST/'corridor_dense_fused.json').write_text(json.dumps(result,indent=2)+'\n')
    print('DENSE_COMPLETE',json.dumps(result),flush=True)
if __name__=='__main__':main()
