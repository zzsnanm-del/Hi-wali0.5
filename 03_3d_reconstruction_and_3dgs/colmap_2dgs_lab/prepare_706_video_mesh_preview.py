#!/usr/bin/env python3
"""Reduce the native video TSDF for viewing, without completing its geometry."""
import sys
import json
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '_deployment/runtime_mesh'))
sys.path.insert(0, str(ROOT))
import open3d as o3d
import numpy as np
import trimesh
from utils.mesh_utils import post_process_mesh

parser = argparse.ArgumentParser()
parser.add_argument('--iteration', type=int, default=7000)
args = parser.parse_args()
suffix = '' if args.iteration == 7000 else f'_{args.iteration}'
folder = ROOT / f'output/706_video_native_mesh{suffix}'
mesh = o3d.io.read_triangle_mesh(str(folder / 'scene_native_tsdf.ply'))
filtered = post_process_mesh(mesh, cluster_to_keep=1)
preview = filtered.simplify_quadric_decimation(300000)
preview.compute_vertex_normals()
colors = np.c_[(np.asarray(preview.vertex_colors).clip(0, 1) * 255).astype('uint8'),
               np.full(len(preview.vertices), 255, dtype='uint8')]
tm = trimesh.Trimesh(vertices=np.asarray(preview.vertices), faces=np.asarray(preview.triangles),
                     vertex_colors=colors, process=False)
tm.export(folder / 'scene_native_tsdf_preview.glb')
report = {
    'source': 'scene_native_tsdf.ply',
    'filter': 'upstream post_process_mesh(cluster_to_keep=1)',
    'simplification': 'Open3D quadric decimation, target 300000 triangles',
    'raw_triangles': len(mesh.triangles), 'largest_component_triangles': len(filtered.triangles),
    'preview_triangles': len(preview.triangles), 'preview_vertices': len(preview.vertices),
    'bounds': tm.bounds.tolist(), 'manual_surfaces_added': False,
}
(folder / 'preview_mesh_report.json').write_text(json.dumps(report, indent=2))
print(json.dumps(report, indent=2))
