"""Copy the prepared two-zone CAD world and attach our existing private Go2."""
import copy,json,hashlib
from pathlib import Path
import xml.etree.ElementTree as E
import mujoco
ROOT=Path('/task');source=Path('/workspace/habitat_gs_data/replicacad/physics/twozone_base_v1');old=ROOT/'scenes/hssd-single-floor-go2-pie';dest=ROOT/'scenes/replicacad-twozone-go2-pie';dest.mkdir(exist_ok=True)
assert not (dest/'manifest.json').exists(), 'Scene already prepared'
x=E.parse(source/'scene.xml').getroot();compiler=x.find('compiler');meshdir=compiler.get('meshdir','.');compiler.set('meshdir','.')
for a in x.findall('asset/*'):
 if a.get('file'):a.set('file',str((source/meshdir/a.get('file')).resolve()))
world=x.find('worldbody');agv=world.find("body[@name='agv']");removed={b.get('name') for b in agv.iter('body')};world.remove(agv)
for b in x.iter('body'):
 for j in list(b):
  if j.tag in ('joint','freejoint'):b.remove(j)
for tag in ('actuator','sensor','equality','keyframe'):
 for n in x.findall(tag):x.remove(n)
for n in list(x.find('contact') or []):
 if n.get('body1') in removed or n.get('body2') in removed:x.find('contact').remove(n)
r=E.parse(old/'robot-native.xml').getroot();top=copy.deepcopy(r.find('default'))
for i,d in enumerate(top.findall('.//default')):
 if not d.get('class'):d.set('class',f'pie_import_defaults_{i}')
d=E.SubElement(x.find('default'),'default',{'class':'pie_import_defaults'});d.extend(list(top))
for a in r.findall('asset/*'):
 a=copy.deepcopy(a)
 if a.get('file') and not Path(a.get('file')).is_absolute():a.set('file',str(ROOT/'vendor/parkour_pie/src/assets/robots/unitree_go2/xmls/assets'/a.get('file')))
 x.find('asset').append(a)
b=copy.deepcopy(r.find("worldbody/body[@name='base_link']"));b.set('childclass','pie_import_defaults');b.set('pos','1.8 0.4 0.35');b.set('quat','1 0 0 0');world.append(b)
for tag in ('actuator','sensor','contact','equality'):
 n=r.find(tag)
 if n is not None:
  t=x.find(tag)
  if t is None:x.append(copy.deepcopy(n))
  else:t.extend(copy.deepcopy(list(n)))
x.find('option').set('timestep','.005');x.find('option').set('iterations','10')
visual=x.find('visual')
if visual is None:visual=E.SubElement(x,'visual')
n=visual.find('map')
if n is None:n=E.SubElement(visual,'map')
n.set('znear','0.00001')
E.ElementTree(x).write(dest/'scene.xml',encoding='unicode')
m=mujoco.MjModel.from_xml_path(str(dest/'scene.xml'));assert m.nq==19 and m.nu==12
manifest=json.loads((source/'manifest.json').read_text());previous=json.loads((old/'manifest.json').read_text())
for k in ('robot','legacy_actuators','pie_camera'):manifest[k]=previous[k]
manifest.update(scene='ReplicaCAD twozone / private Go2 PIE',physics_authority='native MuJoCo CPU / copied Go2 PIE policy',hovsg_scene_adapter=dict(frozen_furniture=True,spawn=[1.8,.4,.35],floor_height=0.,authored_floor_count=1),scene_xml_sha256=hashlib.sha256((dest/'scene.xml').read_bytes()).hexdigest())
manifest['limitations']=['Furniture frozen for repeatable RGB-D mapping; single Go2; no other simulation instance modified']
(dest/'manifest.json').write_text(json.dumps(manifest,indent=2));print(dict(scene=str(dest),bodies=m.nbody,geometries=m.ngeom,actuators=m.nu))
