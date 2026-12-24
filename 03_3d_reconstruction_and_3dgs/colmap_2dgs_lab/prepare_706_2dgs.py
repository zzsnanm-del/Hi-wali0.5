"""Export a flat, centered-pinhole 2DGS pilot without modifying source data."""
import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pycolmap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(str(Path.home() / 'robot_ws/simrecon')))
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output or root / 'data/706_2dgs_pilot'
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite training data: {output}')
    report = json.loads((root / 'output/706_sfm_pilot/report.json').read_text())
    source_model = Path(report['best_model'])
    source_images = root / 'data/706_pilot/images'
    rec = pycolmap.Reconstruction(source_model)
    image_ids = list(rec.reg_image_ids())
    if len(image_ids) != 80:
        raise ValueError(f'Expected the reviewed 80-image pilot; found {len(image_ids)} images')
    manifest, by_camera, original_poses = [], {}, {}
    for image_id in image_ids:
        image = rec.images[image_id]
        name = image.name
        view, filename = name.split('/')
        if view not in {'front', 'right', 'back', 'left', 'up'}:
            raise ValueError(f'Unexpected view: {view}')
        original_poses[image_id] = image.cam_from_world().matrix().copy()
        # A symmetric crop keeps the principal point at the center, as assumed
        # by this repository's FOV-based 2DGS camera implementation.
        top = 0 if view == 'up' else 123
        camera_id = image.camera_id
        previous = by_camera.setdefault(camera_id, top)
        if previous != top:
            raise ValueError('One calibration is shared by incompatible crop settings')
        flat = view + '__' + filename
        manifest.append(dict(image_id=image_id, camera_id=camera_id,
                             source=name, image=flat, crop_top=top, crop_bottom=top))
    if len({m['image'] for m in manifest}) != len(manifest):
        raise ValueError('Flattened image name collision')

    (output / 'images').mkdir(parents=True)
    sparse = output / 'sparse/0'
    sparse.mkdir(parents=True)
    for record in manifest:
        image = rec.images[record['image_id']]
        top = record['crop_top']
        with Image.open(source_images / record['source']) as im:
            if im.size != (1024, 1024):
                raise ValueError(f'Unexpected input dimensions: {record["source"]}')
            im.convert('RGB').crop((0, top, 1024, 1024 - top)).save(
                output / 'images' / record['image'], quality=95, subsampling=0)
        if top:
            # Remove cropped-out triangulated observations before shifting pixel
            # coordinates. Retain feature indices so remaining 3D tracks stay valid.
            for index in range(image.num_points2D()):
                point = image.points2D[index]
                if (point.xy[1] < top or point.xy[1] >= 1024 - top) and point.has_point3D():
                    rec.delete_observation(image.image_id, index)
            for point in image.points2D:
                point.xy = point.xy - np.array([0, top])
        image.name = record['image']
    for camera_id, top in by_camera.items():
        camera = rec.cameras[camera_id]
        if camera.model_name != 'PINHOLE':
            raise ValueError('Expected calibrated PINHOLE cameras')
        params = camera.params.copy()
        camera.height -= 2 * top
        params[3] -= top
        camera.params = params
        assert np.allclose(camera.params[2:], [(camera.width - 1) / 2, (camera.height - 1) / 2])
    rec.write(sparse)
    rec.export_PLY(sparse / 'points3D.ply')

    # Verify with the actual legacy binary reader used by the trainer, avoiding
    # scene/__init__.py and its not-yet-installed CUDA extension imports.
    spec = importlib.util.spec_from_file_location('colmap_reader_check', root / 'scene/colmap_loader.py')
    loader = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loader)
    images = loader.read_extrinsics_binary(str(sparse / 'images.bin'))
    cameras = loader.read_intrinsics_binary(str(sparse / 'cameras.bin'))
    xyz, rgb, _ = loader.read_points3D_binary(str(sparse / 'points3D.bin'))
    assert len(images) == len(manifest) and len(xyz) > 0
    for image_id, image in images.items():
        path = output / 'images' / image.name
        camera = cameras[image.camera_id]
        with Image.open(path) as im:
            assert im.size == (camera.width, camera.height)
        matrix = np.concatenate([loader.qvec2rotmat(image.qvec), image.tvec[:, None]], axis=1)
        assert np.allclose(matrix, original_poses[image_id], atol=1e-8)
    result = dict(source_model=str(source_model), source_images=str(source_images),
                  images=len(images), cameras=len(cameras), points3D=len(xyz),
                  side_image_size=[1024, 778], up_image_size=[1024, 1024],
                  camera_poses_preserved=True, legacy_reader_verified=True,
                  metric_scale_calibrated=False,
                  limitations=['Coarse equipment avoidance by symmetric cropping, not semantic masks.',
                               'Untriangulated features may remain outside cropped image bounds; this is a training export, not a matching database.',
                               'Only 16 timestamps; not a final coverage or accuracy guarantee.'],
                  image_mapping=manifest)
    (output / 'preparation_report.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'image_mapping'}, indent=2))


if __name__ == '__main__':
    main()
