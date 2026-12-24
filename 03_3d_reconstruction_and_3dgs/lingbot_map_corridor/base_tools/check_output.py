"""Read-only numerical QA of saved native LingBot predictions."""
import json
from pathlib import Path
import numpy as np

root = Path('/output')
files = sorted((root / 'predictions').glob('frame_*.npz'))
manifest = json.loads((root / 'run_manifest.json').read_text())
if len(files) != manifest['frame_count']:
    raise RuntimeError(f'Incomplete prediction set: {len(files)}')
poses, intrinsics, confidences, depths = [], [], [], []
sampled = []
finite_count = valid_count = pixel_count = 0
for i, path in enumerate(files):
    with np.load(path) as f:
        E = f['extrinsic']
        convention = manifest.get('saved_extrinsic_convention')
        if convention == 'w2c':
            c2w = np.empty_like(E)
            c2w[:3, :3] = E[:3, :3].T
            c2w[:3, 3] = -c2w[:3, :3] @ E[:3, 3]
        elif convention == 'c2w':
            c2w = E
        else:
            raise RuntimeError('Explicit saved_extrinsic_convention required')
        poses.append(c2w)
        intrinsics.append(f['intrinsic'])
        depth = f['depth'].squeeze()
        conf = f['depth_conf'].squeeze()
        finite_count += int(np.isfinite(depth).sum())
        valid = np.isfinite(depth) & (depth > 0)
        valid_count += int(valid.sum())
        pixel_count += depth.size
        depths.extend(depth[::16, ::16].reshape(-1).tolist())
        confidences.extend(conf[::16, ::16].reshape(-1).tolist())
        # Geometry bounds use native point-head predictions without filtering.
        if i % 10 == 0 and 'world_points' in f:
            sampled.append(f['world_points'][::16, ::16].reshape(-1, 3))
poses = np.asarray(poses, dtype=np.float64)
intrinsics = np.asarray(intrinsics, dtype=np.float64)
centers = poses[:, :3, 3]
steps = np.linalg.norm(np.diff(centers, axis=0), axis=1)
rotation = poses[:, :3, :3]
qa = {
    'saved_frames': len(files),
    'video_time_span_seconds': [manifest['frames'][0]['time_seconds'], manifest['frames'][-1]['time_seconds']],
    'finite_depth_fraction': finite_count / pixel_count,
    'positive_finite_depth_fraction': valid_count / pixel_count,
    'sampled_depth_percentiles_1_50_99': np.nanpercentile(depths, [1, 50, 99]).tolist(),
    'sampled_confidence_percentiles_1_50_99': np.nanpercentile(confidences, [1, 50, 99]).tolist(),
    'all_camera_values_finite': bool(np.isfinite(poses).all() and np.isfinite(intrinsics).all()),
    'rotation_determinant_min_max': [float(np.linalg.det(rotation).min()), float(np.linalg.det(rotation).max())],
    'focal_length_min_max_pixels': [float(intrinsics[:, [0, 1], [0, 1]].min()), float(intrinsics[:, [0, 1], [0, 1]].max())],
    'camera_center_extent_model_units': np.ptp(centers, axis=0).tolist(),
    'camera_step_median_99_max_model_units': np.percentile(steps, [50, 99, 100]).tolist(),
    'largest_camera_step_after_frame': int(np.argmax(steps)),
    'limitations': [
        'Finite positive depth does not prove geometric accuracy.',
        'Camera trajectory drift, wall flatness and global alignment require visual/geometric assessment.',
        'Units are uncalibrated; no meter measurements claimed.',
        'Gravity not estimated. No architectural mesh, semantics or collision generated.',
        'No previous 706 model assets or furniture were used.',
    ],
}
if sampled:
    pts = np.concatenate(sampled)
    pts = pts[np.isfinite(pts).all(axis=1)]
    qa['sampled_point_bounds_percentiles_1_99_model_units'] = np.percentile(pts, [1, 99], axis=0).tolist()
meta = root / 'predictions/meta.npz'
if meta.exists():
    with np.load(meta) as f:
        if 'chunk_scales' in f:
            qa['native_window_scales'] = f['chunk_scales'].tolist()
(root / 'quality_check.json').write_text(json.dumps(qa, indent=2))
print(json.dumps(qa, indent=2))
