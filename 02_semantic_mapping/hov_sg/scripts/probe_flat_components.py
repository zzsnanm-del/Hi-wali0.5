from pathlib import Path
import json
import numpy as np
import habitat_sim
base=Path('/workspace/habitat_gs_data/hssd');pf=habitat_sim.PathFinder();pf.load_nav_mesh(str(base/'captures/house_settled_v11/house.navmesh'))
regions=json.loads((base/'house_stage2/semantics/scenes/105515301_173104305.semantic_config.json').read_text())['region_annotations']
def inside(points,poly):
 x,y=points[:,0],points[:,1];result=np.zeros(len(x),bool)
 for a,b in zip(poly,np.roll(poly,1,axis=0)):
  result^=((a[1]>y)!=(b[1]>y))&(x<(b[0]-a[0])*(y-a[1])/(b[1]-a[1]+1e-12)+a[0])
 return result
out=[]
for island in range(pf.num_islands):
 v=np.asarray(pf.build_navmesh_vertices(island_index=island));flat=v[np.abs(v[:,1]-.1717705)<.025]
 counts={r['name']:int(inside(flat[:,[0,2]],np.array(r['poly_loop'])[:,[0,2]]).sum()) for r in regions}
 out.append(dict(island=island,area=pf.island_area(island),height_min=float(v[:,1].min()),height_max=float(v[:,1].max()),flat_vertices=len(flat),regions={k:c for k,c in counts.items() if c>2}))
Path('/task/docs/scene-flat-components.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
