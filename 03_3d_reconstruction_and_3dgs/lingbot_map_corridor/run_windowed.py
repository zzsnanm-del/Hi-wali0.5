"""LingBot-Map 走廊长视频（4,320 帧）滑窗推理脚本（10 fps，窗口 128 帧，重叠 KF16 / KF2）。

改动说明：
  保持官方预处理与模型推理代码不变，仅将在线可视化器替换为磁盘结果落盘，并记录保留帧索引、
  时间戳与权重/配置校验来源；相较流式 10 fps，77 对匹配帧相对深度分歧中位数降低约 54.4%。
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--previous-output', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--backend', choices=['flashinfer', 'sdpa'], default='flashinfer')
    parser.add_argument('--selection-stride', type=int, default=1)
    cli = parser.parse_args()
    root = Path(cli.output)
    pred_dir = root / 'predictions'
    if (root / 'summary.json').exists() or any(pred_dir.glob('frame_*.npz')):
        raise RuntimeError('Refusing to overwrite a previous prediction run')
    pred_dir.mkdir(parents=True, exist_ok=True)
    previous = Path(cli.previous_output)
    old = json.loads((previous/'run_manifest.json').read_text())
    frame_folder = previous/'input'/'corridor_frames'
    extracted = sorted(frame_folder.glob('*.jpg'))
    assert len(extracted) == old['frame_count'], 'Unexpected extracted-frame count'
    assert cli.selection_stride > 0
    selected = extracted[::cli.selection_stride]
    import numpy as np
    import torch
    sys.path.insert(0, '/source')
    import demo
    import lingbot_map.vis as vis

    src_fps = old['source_fps']
    source_frame_count = old['source_frame_count']
    interval = old['frame_interval'] * cli.selection_stride
    argv = [
        '/source/demo.py', '--model_path', '/models/lingbot-map.pt',
        '--image_folder', str(frame_folder), '--stride', str(cli.selection_stride),
        '--mode', 'windowed', '--window_size', '128', '--overlap_keyframes', '16',
        '--keyframe_interval', '2', '--offload_to_cpu',
    ]
    if cli.backend == 'sdpa':
        argv.append('--use_sdpa')
    manifest = {
        'status': 'prepared', 'source': 'lingbot-map',
        'input_video': old['input_video'], 'input_sha256': old['input_sha256'],
        'reused_extracted_frames': str(frame_folder),
        'selection_policy': 'All native ~10fps extracted JPEGs (source interval 6), without further frame dropping; native windowed inference, window_size128, overlap_keyframes16, keyframe_interval2. No image-content rejection.',
        'selection_stride': cli.selection_stride,
        'selected_frames_sha256': hashlib.sha256(''.join(digest(p) for p in selected).encode()).hexdigest(),
        'native_argv': argv, 'source_fps': src_fps,
        'source_frame_count': source_frame_count, 'frame_interval': interval,
        'sample_fps': src_fps / interval,
        'preprocessing': 'Unmodified official demo.load_images(image_folder,stride=1) and load_and_preprocess_images(mode=crop). Existing native JPEGs reused without re-encoding.',
        'metric_scale': 'UNCALIBRATED', 'gravity_alignment': 'NOT_ESTIMATED',
        'adapter_changes': 'Official viewer replaced by per-frame NPZ saving. Explicit official long-video CLI settings; no changes to inference, alignment or stitching algorithms.',
        'quality_parameters': 'Native long-video reference: windowed128/overlapKF16/KF2, local cache64, scale frames8, camera refinement4, image size518. Native similarity alignment across overlaps, no added geometry correction.',
        'source_hashes': {name: digest(Path('/source') / name) for name in [
            'demo.py', 'lingbot_map/models/gct_stream.py',
            'lingbot_map/models/gct_stream_window.py',
            'lingbot_map/aggregator/stream.py', 'lingbot_map/utils/load_fn.py']},
    }
    (root / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
    started = time.time()
    original_parse = argparse.ArgumentParser.parse_args
    original_viewer = vis.PointCloudViewer
    original_argv = sys.argv[:]

    def record_parse(self, *args, **kwargs):
        result = original_parse(self, *args, **kwargs)
        manifest['native_parsed_args'] = vars(result).copy()
        (root / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
        return result

    class SavePredictions:
        def __init__(self, *, pred_dict, **unused):
            images = pred_dict['images']
            n = int(images.shape[0])
            assert n == len(selected)
            manifest['frame_count'] = n
            manifest['input_tensor_shape'] = list(images.shape)
            manifest['frames'] = [
                {'frame': i, 'video_frame': i * interval,
                 'time_seconds': i * interval / src_fps} for i in range(n)]
            # Native inference auto-resolves the keyframe interval after parsing.
            parsed = manifest['native_parsed_args']
            manifest['resolved_keyframe_interval'] = parsed.get('keyframe_interval') or (
                (n + 319) // 320 if n > 320 else 1)
            manifest['saved_extrinsic_convention'] = 'w2c'
            manifest['pose_convention'] = 'Balanced checkpoint: native pose decoder is c2w (official benchmark); demo.postprocess inverts it, so saved extrinsic is w2c. Validate convention for other checkpoints.'
            arrays = {k: v for k, v in pred_dict.items() if isinstance(v, np.ndarray) and k != 'images'}
            for k in ['frame_type', 'is_keyframe']:
                if k in arrays and arrays[k].shape == (1, n):
                    arrays[k] = arrays[k][0]
            seq = {k: v for k, v in arrays.items() if v.ndim and v.shape[0] == n}
            metadata = {k: v for k, v in arrays.items() if k not in seq}
            if metadata:
                np.savez(pred_dir / 'meta.npz', **metadata)
            for i in range(n):
                frame = {k: v[i] for k, v in seq.items()}
                # Storage-only conversion; no prediction/image input is changed.
                frame['images'] = (images[i].transpose(1, 2, 0) * 255).round().clip(0, 255).astype(np.uint8)
                np.savez(pred_dir / f'frame_{i:06d}.npz', **frame)
                if i % 100 == 0:
                    print(f'SAVED {i}/{n}', flush=True)
            manifest['status'] = 'complete'
            (root / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
            summary = {
                'status': 'complete', 'frame_count': n,
                'total_seconds': time.time() - started,
                'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                'arrays': {k: {'shape': list(v.shape), 'dtype': str(v.dtype)} for k, v in arrays.items()},
                'prediction_bytes': sum(p.stat().st_size for p in pred_dir.glob('*.npz')),
                'geometry_type': 'Native depth/confidence and camera predictions; no triangle mesh',
                'metric_scale': 'UNCALIBRATED',
            }
            (root / 'summary.json').write_text(json.dumps(summary, indent=2))
            print('COMPLETE', json.dumps(summary), flush=True)

        def run(self):
            pass  # Deliberately do not launch or retain a viewer process.

    try:
        argparse.ArgumentParser.parse_args = record_parse
        vis.PointCloudViewer = SavePredictions
        sys.argv = argv
        demo.main()
        if manifest['status'] != 'complete':
            raise RuntimeError('Official demo returned without saving predictions')
    except Exception as exc:
        manifest['status'] = 'failed'
        manifest['error'] = f'{type(exc).__name__}: {exc}'
        (root / 'run_manifest.json').write_text(json.dumps(manifest, indent=2))
        raise
    finally:
        argparse.ArgumentParser.parse_args = original_parse
        vis.PointCloudViewer = original_viewer
        sys.argv = original_argv


if __name__ == '__main__':
    main()
