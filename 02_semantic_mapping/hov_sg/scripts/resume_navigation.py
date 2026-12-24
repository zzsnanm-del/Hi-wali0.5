"""Generate the original native floor navigation graph for the explicit flat Go2 task."""
import os,sys,time
from pathlib import Path
from omegaconf import OmegaConf
from hovsg.graph.graph import Graph
from hovsg.dataloader.hm3dsem import HM3DSemDataset
root=Path('/task');os.chdir(root/'src/HOV-SG');scene=sys.argv[1]
if not all(c.isalnum() or c in '_-' for c in scene):raise ValueError('Invalid scene')
directory=root/'maps/hm3dsem'/scene;config=OmegaConf.load(directory/'runtime-config.yaml')
config.pipeline.single_floor=True;config.pipeline.camera_height='auto';OmegaConf.save(config,directory/'runtime-config.yaml')
query_config=OmegaConf.create(dict(main=dict(device='cuda'),models=OmegaConf.to_container(config.models)))
graph=Graph(query_config);graph.cfg=config
graph.dataset=HM3DSemDataset({'root_dir':str(root/'data/val'/scene),'transforms':None})
graph.load_graph(str(directory/'graph'))
assert len(graph.floors)==1,'This Go2 demo is explicitly single floor'
nav=directory/'graph/nav_graph'
if nav.exists():nav.rename(directory/('nav-before-flat-adaptation-'+str(time.time_ns())))
graph.create_nav_graph()
print('NATIVE_SINGLE_FLOOR_NAVIGATION_READY',flush=True)
