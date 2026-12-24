"""Known RGB-D geometry test for signed voxel keys and weighted fusion."""
from pathlib import Path
import tempfile,json,io,contextlib
import numpy as np
import export_dense as export
with tempfile.TemporaryDirectory(prefix='corridor_export_check_') as td:
    root=Path(td);(root/'predictions').mkdir();K=np.array([[10,0,0],[0,10,0],[0,0,1]],np.float32)
    for i,(tx,rgb,conf) in enumerate([(1,[100,0,0],2.),(1,[0,100,0],3.),(-1,[0,0,100],4.)]):
        E=np.c_[np.eye(3),[tx,0,0]].astype(np.float32)
        np.savez(root/'predictions'/f'frame_{i:06d}.npz',depth=np.ones((4,4,1),np.float32),
            images=np.tile(np.array(rgb,np.uint8),(4,4,1)),depth_conf=np.full((4,4),conf,np.float32),extrinsic=E,intrinsic=K)
    (root/'run_manifest.json').write_text(json.dumps({'saved_extrinsic_convention':'w2c','frame_count':3}))
    (root/'quality_check.json').write_text(json.dumps({'sampled_depth_percentiles_1_50_99':[1,1,1]}))
    export.ROOT=root;export.DEST=root/'exports';export.BATCH=8
    with contextlib.redirect_stdout(io.StringIO()):export.main()
    report=json.loads((export.DEST/'corridor_dense_fused.json').read_text());v=np.memmap(export.DEST/report['asset'],dtype=export.VERT,offset=report['ply_header_bytes'],shape=(report['vertices'],),mode='r')
    assert report['vertices']==32 and report['accepted_observations']==48
    negative=v[v['x']<0];positive=v[v['x']>0]
    assert len(negative)==16 and len(positive)==16
    assert np.all(negative['observation_count']==2) and np.all(positive['observation_count']==1)
    assert np.all(negative['red']==50) and np.all(negative['green']==50) and np.all(negative['blue']==0)
    assert np.all(negative['confidence']==2.5) and np.all(positive['blue']==100)
    assert not (export.DEST/'_fusion_work').exists();del v
print('EXPORTER_CHECK_PASSED: signed coordinates, cross-batch duplicate fusion, weighted RGB/confidence, observation counts and PLY readback')
