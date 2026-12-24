import os
import hashlib
import numpy as np
from artifact import open_ply,SRC,OUT,get_geometry

def write(path,header,expected_count,chunks):
    hdr=[f'element vertex {expected_count}\n'.encode() if h.startswith(b'element vertex ') else h for h in header]
    tmp=path.with_suffix('.ply.part')
    with tmp.open('xb') as handle:
        try:
            handle.writelines(hdr)
            for rows in chunks(): rows.tofile(handle)
        except BaseException:
            tmp.unlink()
            raise
    try:
        proof,actual=open_ply(tmp)
        assert proof==hdr
        pos=0
        for rows in chunks():
            n=len(rows)
            assert rows.tobytes()==actual[pos:pos+n].tobytes()
            pos+=n
        assert pos==len(actual)==expected_count
        os.link(tmp,path)
    finally:
        tmp.unlink()
    print(path,expected_count,'verified')

OUT.mkdir(parents=True, exist_ok=True)
hdr,rows=open_ply(SRC)
with SRC.open('rb') as src:
    sha=hashlib.sha256()
    for b in iter(lambda:src.read(1048576),b''): sha.update(b)
assert sha.hexdigest()=='9e553b105f48249b478ca07e3becf7800f483b1a4ef98103a7d57a616685780f'
meta=np.load('selection.npz')
indices,selected=meta['ids'],meta['selected']
n=len(indices)
assert np.array_equal(np.flatnonzero(selected),indices)
edits=rows[indices].copy()
for k in range(3): edits[f'scale_{k}']=np.log(meta['axes'][:,k])
for k,key in enumerate(('rot_1','rot_2','rot_3','rot_0')): edits[key]=meta['quat'][:,k]
change_fields={f'scale_{k}' for k in range(3)}|{f'rot_{k}' for k in range(4)}
for key in rows.dtype.names:
    if key not in change_fields: assert edits[key].tobytes()==rows[key][indices].tobytes()
_,old_sc,_,_=get_geometry(rows[indices])
_,new_sc,_,_=get_geometry(edits)
assert np.all(np.sort(new_sc,axis=1)<=np.sort(old_sc,axis=1)*(1+1e-5))
assert np.all(np.sort(new_sc,axis=1)[:,-1]<np.sort(old_sc,axis=1)[:,-1]*(1+1e-6))
assert np.all(new_sc.prod(axis=1)<old_sc.prod(axis=1))
print('selected',n,'final flags',meta['flags'].sum(axis=0),'volume ratio p10/p50/p90',
      np.round(np.percentile(new_sc.prod(axis=1)/old_sc.prod(axis=1),(10,50,90)),3))
def make_chunks(mode):
    for first in range(0,len(rows),24576):
        last=min(first+24576,len(rows))
        if mode=='shrink':
            out=rows[first:last].copy()
            a,b=np.searchsorted(indices,[first,last])
            out[indices[a:b]-first]=edits[a:b]
            yield out
        else:
            mask=selected[first:last]
            yield rows[first:last][mask if mode=='debug' else ~mask]
for name,count in (('remove',len(rows)-n),('shrink',len(rows)),('debug',n)):
    write(OUT/f'{SRC.stem}_artifact_{name}.ply',hdr,count,lambda:make_chunks(name))
