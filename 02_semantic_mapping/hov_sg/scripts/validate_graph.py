"""Audit actual serialized native graph and display export, without substituting labels."""
import json
from pathlib import Path
import numpy as np
root=Path('/task');state=root/'state'
g=json.loads((state/'graph-display.json').read_text());m=json.loads((state/'model-status.json').read_text())
assert m['state']=='ready',m
assert len(g['floors'])==1 and len(g['rooms'])>=2 and len(g['objects'])>0
floors={f['id'] for f in g['floors']};rooms={r['id'] for r in g['rooms']};objects={o['id'] for o in g['objects']}
assert len(objects)==len(g['objects'])
assert all(r['floor_id'] in floors for r in g['rooms']) and all(o['room_id'] in rooms for o in g['objects'])
assert all(set(r['objects'])<=objects for r in g['rooms'])
assert g['graph_nodes']==1+len(floors)+len(rooms)+len(objects)
assert g['graph_edges']==len(floors)+len(rooms)+len(objects)
e=np.array(g['nav_edges']);assert e.ndim==3 and e.shape[1:]==(2,3) and len(e)>0 and np.isfinite(e).all()
with np.load(state/'graph-cloud.npz') as cloud:
 assert len(cloud['points'])>1000 and np.isfinite(cloud['points']).all()
 display_points=len(cloud['points'])
directory=Path(g['directory'])
for name in ['full_pcd.ply','full_feats.pt','mask_feats.pt','graph/nav_graph/global_nav_graph_graph.json']:assert (directory/name).is_file(),name
vertices=None
with (directory/'full_pcd.ply').open('rb') as f:
 for _ in range(100):
  line=f.readline().decode('ascii').strip()
  if line.startswith('element vertex '):vertices=int(line.split()[-1])
  if line=='end_header':break
r=dict(floors=len(floors),rooms=len(rooms),objects=len(objects),native_graph_nodes=g['graph_nodes'],native_graph_edges=g['graph_edges'],native_nav_nodes=m['nav_nodes'],native_nav_edges=m['nav_edges'],native_point_count=vertices,display_point_count=display_points,graph_relationships_valid=True,native_outputs_present=True,semantic_ground_truth_used=False,pose_source='simulation ground truth; prepared offline RGB-D baseline',graph_directory=str(directory))
(root/'docs/native-graph-validation.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2))
