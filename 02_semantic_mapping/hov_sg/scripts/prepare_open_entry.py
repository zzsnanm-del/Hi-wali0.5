"""Owned scene variant only: remove entrance cabinet/seat-like table and contents."""
import json,copy,hashlib
from pathlib import Path
import xml.etree.ElementTree as E
ROOT=Path('/task');source=ROOT/'scenes/replicacad-twozone-go2-pie';dest=ROOT/'scenes/replicacad-twozone-open-entry-go2-pie';dest.mkdir(exist_ok=True)
assert not (dest/'manifest.json').exists()
x=E.parse(source/'scene.xml').getroot();manifest=json.loads((source/'manifest.json').read_text());bodies={b.get('name'):b for b in x.iter('body')};removed=[]
for record in manifest['rigid']:
 name=record['handle'];position=list(map(float,bodies[record['body']].get('pos','0 0 0').split()))
 main=record['body'] in ('rigid_110','rigid_119')
 contents=name.startswith('zoneA__') and any(k in name for k in ('_book_','_box_','_picture_','_umbrella_')) and 3.95<position[0]<4.5 and -5.3<position[1]<-4.05
 if main or contents:removed.append({**record,'position':position,'reason':'entrance obstacle' if main else 'cabinet/entrance contents'})
assert {r['body'] for r in removed}>={'rigid_110','rigid_119'}
parents={c:p for p in x.iter() for c in p};removed_names=set()
for r in removed:
 b=bodies[r['body']];removed_names.update(c.get('name') for c in b.iter('body'));parents[b].remove(b)
contact=x.find('contact')
if contact is not None:
 for n in list(contact):
  if n.get('body1') in removed_names or n.get('body2') in removed_names:contact.remove(n)
E.ElementTree(x).write(dest/'scene.xml',encoding='unicode')
manifest['rigid']=[r for r in manifest['rigid'] if r['body'] not in removed_names];manifest['scene']='ReplicaCAD twozone open entrance / private Go2 PIE';manifest['removed_objects']=removed;manifest['scene_xml_sha256']=hashlib.sha256((dest/'scene.xml').read_bytes()).hexdigest();(dest/'manifest.json').write_text(json.dumps(manifest,indent=2))
config=json.loads((ROOT/'config/active-scene.json').read_text());config.update(id='replicacad-twozone-open-entry-v2',label='ReplicaCAD 双区域 · 入口清障 · 单层',removed_rigid_handles=[r['handle'] for r in removed]);(dest/'active-scene.json').write_text(json.dumps(config,ensure_ascii=False,indent=2))
(ROOT/'docs/20261020-removed-entrance-objects.json').write_text(json.dumps(removed,ensure_ascii=False,indent=2));print('Prepared private open-entrance scene:',len(removed),'objects including two obstacles and their contents')
