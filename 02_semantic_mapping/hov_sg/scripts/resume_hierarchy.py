"""Resume native hierarchy construction from a completed native feature-map checkpoint.

Implements the recovery path documented in upstream application/create_graph.py;
it never substitutes scene labels or recomputes semantics using ground truth.
"""
import sys,time,os
from pathlib import Path
from omegaconf import OmegaConf
from hovsg.graph.graph import Graph
scene=sys.argv[1]
if not scene or not all(c.isalnum() or c in '_-' for c in scene):raise ValueError('Invalid scene')
root=Path('/task');os.chdir(root/'src/HOV-SG');directory=root/'maps/hm3dsem'/scene
for name in ['full_pcd.ply','mask_feats.pt','full_feats.pt']:
 if not (directory/name).is_file():raise ValueError('Feature checkpoint is incomplete: '+name)
config=OmegaConf.load(root/'src/HOV-SG/config/create_graph.yaml')
config.main.package_path='/task/src/HOV-SG/hovsg';config.main.dataset='hm3dsem';config.main.dataset_path=str(root/'data/val'/scene);config.main.save_path=str(directory);config.main.scene_id=scene
config.pipeline.camera_height='auto';config.pipeline.single_floor=True
config.models.clip.checkpoint='/task/checkpoints/laion2b_s32b_b79k.bin';config.models.sam.checkpoint='/task/checkpoints/sam_vit_h_4b8939.pth'
if (directory/'graph').exists():(directory/'graph').rename(directory/('graph-before-repair-'+str(time.time_ns())))
OmegaConf.save(config,directory/'runtime-config.yaml')
graph=Graph(config)
graph.load_full_pcd(str(directory))
graph.load_full_pcd_feats(str(directory),normalize=False)
graph.load_masked_pcds(str(directory))
assert len(graph.mask_feats)==len(graph.mask_pcds)>0
# Graph.build_graph consumes full point cloud and mask features. The original
# mask vectors are preserved exactly (no added normalization on reload).
graph.build_graph(save_path=str(directory))
