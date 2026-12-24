"""Verified D435i uploads. Only metadata.csv defines the current, usable set."""
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tempfile
import threading
from PIL import Image

ROOT = Path(__file__).resolve().parent / 'roi_inbox'
LOCK = threading.Lock()
LIMIT = 5*1024*1024
FIELDS = ('id','source','batch','door_id','door_type','side','state','binary_label','view',
          'station','gap_mm','timestamp_utc','revision','roi','image_path','crop_path',
          'original_sha256','crop_sha256','signature','model_id','review','received_utc','is_hard')

NEGATIVE_FIELDS=('id','source','batch','door_type','side','state','station','timestamp_utc',
                 'image_path','label_path','original_sha256','signature','received_utc')

def digest(data):
    return hashlib.sha256(data).hexdigest()

def check(ok):
    if not ok:
        raise ValueError('无效的 ROI 同步数据。')

def image(data, size):
    with Image.open(io.BytesIO(data)) as im:
        check(im.format=='PNG' and im.size==size and im.mode=='RGB')
        im.load()
        return im.copy()

def read_index(root):
    path = root/'metadata.csv'
    if not path.exists():
        return {}
    with path.open(encoding='utf-8-sig',newline='') as fp:
        return {r['id']:r for r in csv.DictReader(fp)}

def write_index(root, rows):
    root.mkdir(parents=True,exist_ok=True)
    temp = root/'.metadata.new'
    with temp.open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=NEGATIVE_FIELDS if root.name=='background' else FIELDS,extrasaction='ignore')
        writer.writeheader()
        for row in sorted(rows.values(),key=lambda r:(r['timestamp_utc'],r['id'])):
            writer.writerow(dict(row,is_hard=int(row['state']=='ajar')))
        fp.flush()
        os.fsync(fp.fileno())
    temp.replace(root/'metadata.csv')

def upload(root, rows, src, packet, data):
    meta=packet['meta']
    check(isinstance(meta,dict) and meta['source']==src)
    key=meta['id']
    check(re.fullmatch('[a-f0-9]{32}',key))
    check(re.fullmatch('[A-Za-z0-9_-]{1,48}',meta['batch']))
    check(re.fullmatch(r'[\w-]{1,48}',meta['door_id']))
    check(re.fullmatch(r'[\w-]{0,48}',meta['station']))
    check(meta['view'] in ('','left','right','front'))
    check(re.fullmatch(r'(?:[0-9]{1,4}(?:\.[0-9])?)?',meta['gap_mm']))
    check(meta['door_type'] in ('single','double') and meta['side'] in ('inside','outside'))
    check(meta['state'] in ('ajar','closed','open'))
    check(type(meta['revision']) is int and meta['revision']>0)
    check(isinstance(meta['timestamp_utc'],str) and meta['timestamp_utc'][:1].isdigit())
    datetime.fromisoformat(meta['timestamp_utc'].replace('Z','+00:00'))
    check(re.fullmatch('[A-Za-z0-9_-]{0,128}',meta['model_id']))
    check(meta['review'] in ('pending','approved','rejected','none'))
    box=meta['roi']
    check(isinstance(box,list) and len(box)==4 and all(type(n) is int for n in box))
    x,y,r,b=box
    check(0<=x<=r-16 and r<=1280 and 0<=y<=b-16 and b<=720)
    n=packet['length']
    check(type(n) is int and 0<n<=LIMIT and 0<len(data)-n<=LIMIT)
    raw,crop=data[:n],data[n:]
    hashes=[digest(raw),digest(crop)]
    check(hashes==packet['hashes'])
    sig=digest(json.dumps(meta,sort_keys=True,separators=(',',':')).encode())
    check(sig==packet['signature'])
    try:
        ref=image(raw,(1280,720)).crop(tuple(box))
        check(ref.tobytes()==image(crop,(r-x,b-y)).tobytes())
    except (Image.DecompressionBombError,OSError) as e:
        raise ValueError('无法读取 RGB PNG。') from e
    rel=Path(meta['batch'],meta['door_type'],meta['side'],meta['state'],key,sig)
    dst=root/rel
    check(dst.resolve()==dst)
    dst.parent.mkdir(parents=True,exist_ok=True)
    row=dict(meta,signature=sig,original_sha256=hashes[0],crop_sha256=hashes[1],
             binary_label='Closed' if meta['state']=='closed' else 'Open',
             image_path=str(rel/'original.png'),crop_path=str(rel/'crop.png'),
             received_utc=datetime.now(timezone.utc).isoformat())
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=dst.parent,prefix='.incoming-') as tmp:
            folder=Path(tmp)
            for name,body in (('original.png',raw),('crop.png',crop),
                              ('sample.json',json.dumps(row,ensure_ascii=False,indent=2).encode())):
                with (folder/name).open('wb') as fp:
                    fp.write(body)
                    fp.flush()
                    os.fsync(fp.fileno())
            folder.rename(dst)
    stored=json.loads((dst/'sample.json').read_text())
    check(stored['signature']==sig and stored['id']==key)
    check([digest((dst/name).read_bytes()) for name in ('original.png','crop.png')]==hashes)
    rows[key]=dict(stored,roi=json.dumps(box))
    write_index(root,rows)
    return dict(id=key,signature=sig,hashes=hashes)

def save_negative(root,rows,packet,raw):
    meta=packet['meta']
    check(isinstance(meta,dict) and meta['source']=='background' and meta['door_type']=='no_door'
          and meta['state']=='none' and meta['side'] in ('inside','outside'))
    key=meta['id']
    check(re.fullmatch('[a-f0-9]{32}',key) and re.fullmatch('[A-Za-z0-9_-]{1,48}',meta['batch']))
    check(re.fullmatch(r'[\w-]{0,48}',meta['station']))
    check(re.fullmatch(r'[0-9T:.\-]+Z',meta['timestamp_utc']))
    datetime.fromisoformat(meta['timestamp_utc'].replace('Z','+00:00'))
    check(0<len(raw)==packet['length']<=LIMIT)
    hashes=[digest(raw)]
    sig=digest(json.dumps(meta,sort_keys=True,separators=(',',':')).encode())
    check(hashes==packet['hashes'] and sig==packet['signature'])
    try:
        image(raw,(1280,720))
    except (OSError,Image.DecompressionBombError) as exc:
        raise ValueError('无门原图读取失败。') from exc
    rel=Path(meta['batch'],meta['side'],key)
    png=Path('images')/rel.with_suffix('.png')
    label=Path('labels')/rel.with_suffix('.txt')
    for path,data in ((root/label,b''),(root/png,raw)):
        check(path.resolve()==path)
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            check(path.read_bytes()==data)
            continue
        temp=path.with_suffix('.part')
        with temp.open('wb') as fp:
            fp.write(data)
            fp.flush()
            os.fsync(fp.fileno())
        temp.replace(path)
    check(digest((root/png).read_bytes())==hashes[0] and (root/label).stat().st_size==0)
    rows[key]=dict(meta,signature=sig,original_sha256=hashes[0],image_path=str(png),
                   label_path=str(label),received_utc=datetime.now(timezone.utc).isoformat())
    write_index(root,rows)
    return dict(id=key,signature=sig,hashes=hashes)


def receive(body):
    line,sep,data=body.partition(b'\n')
    check(sep and len(line)<=32768)
    packet=json.loads(line)
    src=packet['source']
    check(src in ('collection','validation','background'))
    root=ROOT/src
    with LOCK:
        rows=read_index(root)
        if packet['op']=='list':
            return {'active':{k:r['signature'] for k,r in rows.items()
                              if all((root/r[c]).is_file() for c in ('image_path','label_path' if src=='background' else 'crop_path'))}}
        if packet['op']=='withdraw':
            # Exclude a deleted or reopened sample. Keep the last verified files for recovery.
            key=packet['id']
            if key in rows and rows[key]['signature']==packet['signature']:
                if src=='background':
                    for col in ('image_path','label_path'):
                        path=root/rows[key][col]
                        check(path.resolve()==path and path.is_relative_to(root))
                        if path.exists():
                            moved=ROOT.parent/'.withdrawn_background'/path.relative_to(root)
                            moved.parent.mkdir(parents=True,exist_ok=True)
                            path.replace(moved)
                del rows[key]
                write_index(root,rows)
            return {'withdrawn':key not in rows}
        check(packet['op']=='put')
        if src=='background':
            return save_negative(root,rows,packet,data)
        return upload(root,rows,src,packet,data)
