#!/usr/bin/env python3
"""Thin launcher for upstream SimRecon's GaussianExtractor; no supplied room geometry."""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Task-local compatibility overlay; preserve base env_isaaclab's Open3D.
sys.path.insert(0, str(ROOT / '_deployment/runtime_mesh'))
import numpy as np
import open3d as o3d
import torch
import trimesh

sys.path.insert(0, str(ROOT))
from arguments import ModelParams, PipelineParams
from scene import GaussianModel, Scene
from gaussian_renderer import render
from utils.mesh_utils import GaussianExtractor
from utils.mesh_utils import to_cam_open3d
from PIL import Image


def main():
    torch.set_num_threads(4)
    # Open3D 0.20's scalable TSDF can silently return empty geometry. Verify the
    # actual installed backend before interpreting any scene reconstruction.
    k = o3d.camera.PinholeCameraIntrinsic(160, 120, 100., 100., 79.5, 59.5)
    probe = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.full((120, 160, 3), 128, dtype='uint8')),
        o3d.geometry.Image(np.full((120, 160), 2, dtype='float32')),
        depth_scale=1., depth_trunc=5., convert_rgb_to_intensity=False)
    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=.03, sdf_trunc=.12,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    volume.integrate(probe, k, np.eye(4))
    probe_mesh = volume.extract_triangle_mesh()
    assert len(probe_mesh.vertices) > 100, 'TSDF backend failed synthetic plane check'
    parser = argparse.ArgumentParser()
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument('--iteration', type=int, default=7000)
    parser.add_argument('--run-name', default='706_2dgs_preview')
    parser.set_defaults(source_path=str(ROOT / 'data/706_2dgs_pilot'), resolution=2, data_device='cpu')
    args = parser.parse_args()
    params = mp.extract(args)
    pipeline = pp.extract(args)
    source = ROOT / f'output/{args.run_name}/point_cloud/iteration_{args.iteration}/point_cloud.ply'
    suffix = '' if args.iteration == 7000 else f'_{args.iteration}'
    out = ROOT / f'output/706_video_native_mesh{suffix}'
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    gaussians = GaussianModel(3)
    gaussians.set_segfeat_params(params)
    gaussians.load_ply(str(source))
    scene = Scene(params, gaussians, loaded_gaussian=True)
    cameras = scene.getTrainCameras()
    extractor = GaussianExtractor(gaussians, render, pipeline)
    extractor.reconstruction(cameras)
    all_cameras = list(extractor.viewpoint_stack)
    all_depths = list(extractor.depthmaps)
    all_rgbs = list(extractor.rgbmaps)
    tests = []
    for label, indices, voxel_test, sdf_test in [('single_view', [0], .03, .12),
                                               ('coarse_all', list(range(len(cameras))), .06, .24)]:
        extractor.viewpoint_stack = [all_cameras[i] for i in indices]
        extractor.depthmaps = [all_depths[i] for i in indices]
        extractor.rgbmaps = [all_rgbs[i] for i in indices]
        test_mesh = extractor.extract_mesh_bounded(voxel_size=voxel_test, sdf_trunc=sdf_test, depth_trunc=15.)
        o3d.io.write_triangle_mesh(str(out / f'diagnostic_{label}.ply'), test_mesh)
        tests.append({'test': label, 'vertices': len(test_mesh.vertices), 'triangles': len(test_mesh.triangles),
                      'bounds': [test_mesh.get_min_bound().tolist(), test_mesh.get_max_bound().tolist()]})
    (out / 'fusion_diagnostics.json').write_text(json.dumps(tests, indent=2))
    extractor.viewpoint_stack = all_cameras
    extractor.depthmaps = all_depths
    extractor.rgbmaps = all_rgbs
    diagnostics = []
    for i, (cam, cam_o3d, depth, rgb) in enumerate(zip(cameras, to_cam_open3d(cameras), extractor.depthmaps, extractor.rgbmaps)):
        d = depth.numpy().squeeze()
        diagnostics.append({'name': cam.image_name, 'K': cam_o3d.intrinsic.intrinsic_matrix.tolist(),
                            'depth_quantiles': np.quantile(d, [0, .1, .5, .9, 1]).tolist(),
                            'camera_center': cam.camera_center.cpu().numpy().tolist()})
        if i % 16 == 0:
            Image.fromarray((rgb.numpy().transpose(1, 2, 0).clip(0, 1) * 255).astype('uint8')).save(out / f'view_{i:02d}.jpg')
            np.save(out / f'depth_{i:02d}.npy', d)
    (out / 'depth_diagnostics.json').write_text(json.dumps(diagnostics, indent=2))
    samples = np.concatenate([d.numpy().ravel()[::32] for d in extractor.depthmaps])
    samples = samples[np.isfinite(samples) & (samples > 0)]
    depth_trunc = float(np.clip(np.quantile(samples, .99) * 1.1, 8, 20))
    voxel = .03
    mesh = extractor.extract_mesh_bounded(voxel_size=voxel, sdf_trunc=voxel * 4,
                                         depth_trunc=depth_trunc)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(str(out / 'scene_native_tsdf.ply'), mesh)
    colors = np.c_[np.clip(np.asarray(mesh.vertex_colors) * 255, 0, 255).astype('uint8'),
                   np.full(len(mesh.vertices), 255, dtype='uint8')]
    tm = trimesh.Trimesh(vertices=np.asarray(mesh.vertices), faces=np.asarray(mesh.triangles),
                         vertex_colors=colors, process=False)
    tm.export(out / 'scene_native_tsdf.glb')
    clusters, counts, areas = mesh.cluster_connected_triangles()
    counts = np.asarray(counts)
    report = {
        'method': 'Unmodified upstream utils.mesh_utils.GaussianExtractor.reconstruction + extract_mesh_bounded',
        'open3d_version': o3d.__version__, 'open3d_path': o3d.__file__,
        'synthetic_plane_check_vertices': len(probe_mesh.vertices),
        'input_gaussians': str(source),
        'input_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'camera_count': len(cameras), 'gaussian_count': len(gaussians.get_xyz),
        'training_iteration': args.iteration,
        'units': 'uncalibrated SfM units, not metres',
        'voxel_size': voxel, 'sdf_trunc': voxel * 4, 'depth_trunc': depth_trunc,
        'vertices': len(mesh.vertices), 'triangles': len(mesh.triangles),
        'connected_components': len(counts),
        'largest_components_triangles': sorted(counts.tolist(), reverse=True)[:10],
        'bounds': tm.bounds.tolist(), 'watertight': bool(tm.is_watertight),
        'elapsed_seconds': time.time() - started,
        'manual_geometry_or_survey_inputs': [],
        'limitations': ['Observed surfaces only; no invented walls, hole filling, or architectural regularization',
                        'Geometry quality and global scale have not been independently validated'],
    }
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
