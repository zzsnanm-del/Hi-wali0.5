from pathlib import Path
import json,collections
import numpy as np
import habitat_sim
r=Path('/task');base=Path('/workspace/habitat_gs_data/hssd')
pf=habitat_sim.PathFinder();assert pf.load_nav_mesh(str(base/'captures/house_settled_v11/house.navmesh'))
v=np.asarray(pf.build_navmesh_vertices());heights=collections.Counter(np.round(v[:,1],2))
regions=json.loads((base/'house_stage2/semantics/scenes/105515301_173104305.semantic_config.json').read_text())['region_annotations']
report=dict(scene='HSSD 105515301_173104305',regions=[dict(name=x['name'],floor_height=x['floor_height']) for x in regions],nav_area_m2=pf.navigable_area,nav_islands=pf.num_islands,nav_vertices=len(v),height_histogram={str(k):int(c) for k,c in heights.most_common(15)},bounds=v.min(axis=0).tolist()+v.max(axis=0).tolist())
report['island_areas']=[pf.island_area(i) for i in range(pf.num_islands)]
p=(r/'docs/scene-probe.json');p.write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
np.save(r/'scenes/hssd-navmesh-vertices.npy',v)
