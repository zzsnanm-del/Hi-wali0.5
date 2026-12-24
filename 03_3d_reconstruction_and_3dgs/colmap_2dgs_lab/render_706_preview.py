"""Render the saved 706 2DGS using its native renderer; no viewer service."""
import argparse
import ast
import json
import os
from pathlib import Path
import sys
import time


def read_config(path):
    expression = ast.parse(path.read_text(), mode='eval').body
    if not isinstance(expression, ast.Call) or not isinstance(expression.func, ast.Name) or expression.func.id != 'Namespace' or expression.args:
        raise ValueError('Expected a literal argparse Namespace in cfg_args')
    return argparse.Namespace(**{k.arg: ast.literal_eval(k.value) for k in expression.keywords if k.arg})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(str(Path.home() / 'robot_ws/simrecon')))
    parser.add_argument('--model', type=Path)
    parser.add_argument('--iteration', type=int, default=7000)
    args = parser.parse_args()
    root = args.root.resolve()
    model = args.model.resolve() if args.model else root / 'output/706_2dgs_preview'
    ply = model / f'point_cloud/iteration_{args.iteration}/point_cloud.ply'
    # A trainer at its final step may still be writing a large PLY/checkpoint.
    for directory in Path('/proc').iterdir():
        if not directory.name.isdigit() or int(directory.name) == os.getpid():
            continue
        try:
            cmd = (directory / 'cmdline').read_bytes().split(b'\0')
            text = b' '.join(cmd).decode(errors='replace')
            if Path(cmd[0].decode(errors='replace')).name.startswith('python') and 'train_2dgs.py' in text and str(model) in text:
                raise RuntimeError('The trainer is still running. Wait for Training complete before rendering.')
        except (OSError, IndexError):
            pass
    if not ply.is_file():
        raise FileNotFoundError(f'Trained model has not been saved: {ply}')
    sys.path.insert(0, str(root))
    import numpy as np
    from PIL import Image, ImageDraw
    import torch
    from arguments import PipelineParams
    from scene import Scene, GaussianModel
    from gaussian_renderer import render

    if not torch.cuda.is_available():
        raise RuntimeError('Activate env_isaaclab with its CUDA library paths first')
    cfg = read_config(model / 'cfg_args')
    cfg.model_path = str(model)
    cfg.data_device = 'cpu'
    gaussians = GaussianModel(cfg.sh_degree)
    scene = Scene(cfg, gaussians, shuffle=False, loaded_gaussian=True)
    gaussians.load_ply(str(ply))
    pipe_parser = argparse.ArgumentParser(add_help=False)
    params = PipelineParams(pipe_parser)
    pipe = params.extract(pipe_parser.parse_args([]))
    background = torch.tensor([1., 1., 1.] if cfg.white_background else [0., 0., 0.], device='cuda')
    cameras = scene.getTrainCameras()
    groups = {name: sorted([c for c in cameras if c.image_name.startswith(name + '__')], key=lambda c: c.image_name)
              for name in ['front', 'back', 'left', 'right']}
    if any(not group for group in groups.values()):
        raise ValueError('Missing one of the expected camera directions')
    selected = [groups['front'][0], groups['front'][len(groups['front']) // 2],
                groups['back'][len(groups['back']) // 2], groups['left'][-1],
                groups['right'][0], groups['right'][len(groups['right']) // 2]]
    output = model / 'render_preview'
    output.mkdir(exist_ok=True)
    panels, metrics = [], []
    started = time.monotonic()
    with torch.no_grad():
        for index, camera in enumerate(selected):
            predicted = render(camera, gaussians, pipe, background)['render'].clamp(0, 1)
            target = camera.original_image[:3].to('cuda').clamp(0, 1)
            if not torch.isfinite(predicted).all():
                raise ValueError(f'Non-finite rendered pixels for {camera.image_name}')
            mse = float((predicted - target).square().mean().item())
            metrics.append(dict(image=camera.image_name, psnr_db=-10 * np.log10(max(mse, 1e-12))))
            images = []
            for label, tensor in [('original', target), ('2dgs', predicted)]:
                data = (tensor.permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
                image = Image.fromarray(data)
                image.save(output / f'{camera.image_name}_{label}.png')
                thumb = image.resize((384, 292))
                panel = Image.new('RGB', (384, 324), (30, 30, 30))
                panel.paste(thumb, (0, 32))
                ImageDraw.Draw(panel).text((8, 10), f'{label} | {camera.image_name}', fill='white')
                images.append(panel)
            pair = Image.new('RGB', (768, 324))
            pair.paste(images[0], (0, 0)); pair.paste(images[1], (384, 0))
            panels.append(pair)
            print(f'RENDERED {index + 1}/{len(selected)} {camera.image_name}', flush=True)
    contact = Image.new('RGB', (1536, 972))
    for i, panel in enumerate(panels):
        contact.paste(panel, ((i % 2) * 768, (i // 2) * 324))
    contact.save(output / 'comparison.jpg', quality=95)
    report = dict(model=str(ply), iteration=args.iteration, gaussians=len(gaussians.get_xyz),
                  rendered_views=len(metrics), elapsed_render_s=time.monotonic() - started,
                  metrics=metrics, views_used_for_training=True,
                  metric_scale_calibrated=False,
                  limitations=['Training-view appearance check only, not held-out evaluation.',
                               'Image similarity does not prove geometric or dimensional accuracy.',
                               'No mesh, collision geometry or physical properties are produced.'])
    (output / 'render_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))
    print('COMPARISON', output / 'comparison.jpg')


if __name__ == '__main__':
    main()
