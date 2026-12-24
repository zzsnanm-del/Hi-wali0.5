"""在 GraspGenX 的 Python 环境推理，返回 NERO 基座坐标系中的抓取。"""

from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np

GRASPGEN_ROOT = Path(str(Path.home() / 'robot_ws/GraspGenX'))
GRIPPER = 'nero_step'
CANDIDATES = 100
TOP = 5
MIN_POINTS = 40
MAX_POINTS = 8192


def transform(points, pose):
    return points @ pose[:3, :3].T + pose[:3, 3]


def grasp_candidates(result, plane=None):
    """以同一 CAD 根模型计算 SDK 法兰、指尖位置和桌面间距。"""
    poses = np.asarray(result['poses']).reshape(-1, 4, 4)
    flange_from_root = np.asarray(result['T_sdk_flange_from_ggx_root'])
    flange = poses @ np.linalg.inv(flange_from_root)
    tip = poses[:, :3, 3] + poses[:, :3, 2] * result['tip_z_m']
    clearance = [None] * len(poses)
    if plane is not None:
        support = np.asarray(result['mesh_hull'])
        normal_in_root = poses[:, :3, :3].transpose(0, 2, 1) @ plane[:3]
        clearance = (np.min(normal_in_root @ support.T, axis=1) + poses[:, :3, 3] @ plane[:3] + plane[3]).tolist()
    return [{'rank': i, 'score': score, 'branch': branch,
             'T_base_from_ggx_root': root.tolist(), 'T_base_from_sdk_flange': sdk.tolist(),
             'tip_base_m': point.tolist(), 'open_cad_table_clearance_m': distance}
            for i, (score, branch, root, sdk, point, distance) in enumerate(
                zip(result['scores'], result['branches'], poses, flange, tip, clearance), 1)]


class JsonWorker:
    def __init__(self, command, name, env):
        self.command = command
        self.name = name
        self.env = env
        self.process = None
        self.executor = ThreadPoolExecutor(max_workers=1)

    def submit(self, request):
        if self.process is None or self.process.poll() is not None:
            if self.process is not None:
                self.process.stdin.close()
                self.process.stdout.close()
            self.process = subprocess.Popen(self.command, env=self.env, stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, text=True)
        return self.executor.submit(self._request, self.process, request)

    def _request(self, process, request):
        process.stdin.write(json.dumps(request, separators=(',', ':')) + '\n')
        process.stdin.flush()
        line = process.stdout.readline()
        if not line:
            raise RuntimeError(f'{self.name} 工作进程已退出，详见终端日志')
        result = json.loads(line)
        if 'error' in result:
            raise RuntimeError(result['error'])
        return result

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.executor.shutdown()
        if self.process is not None:
            self.process.stdin.close()
            self.process.stdout.close()


class GraspGenClient(JsonWorker):
    def __init__(self, root=GRASPGEN_ROOT):
        super().__init__([str(root / '.venv-reuse/bin/python'), '-Bu', __file__, str(root)],
                         'GraspGen-X', {**os.environ, 'CUDA_CACHE_DISABLE': '1'})

    def submit(self, points):
        if len(points) > MAX_POINTS:
            indices = np.random.default_rng(19).choice(len(points), MAX_POINTS, replace=False)
            points = points[indices]
        # Encode in the worker thread, allowing the RGB-D loop to continue.
        return super().submit(points)

    def _request(self, process, points):
        return super()._request(process, points.tolist())


class NeroFilterClient(JsonWorker):
    def __init__(self, root):
        python = Path(__file__).resolve().parent.parent / 'nero/.venv/bin/python'
        script = Path(__file__).with_name('nero_filter.py')
        super().__init__([str(python), '-Bu', str(script), str(root)], 'NERO 离线筛选',
                         {**os.environ, 'PYTHONPATH': '/usr/lib/python3/dist-packages', 'OPENBLAS_NUM_THREADS': '1'})

    def _request(self, process, request):
        return super()._request(process, {k: v.tolist() if isinstance(v, np.ndarray) else v
                                          for k, v in request.items()})


def worker(root):
    # 库的 stdout 日志转到终端，独立保留一条 JSON 响应管道。
    with os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1) as reply:
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        sys.path.insert(0, str(root))
        import trimesh

        from graspgenx.grasp_server import GraspGenXSampler
        from graspgenx.samplers import run_planner_on_object
        from graspgenx.utils.checkpoint_io import load_model_cfg

        checkpoints = root / 'ext/graspgenx_checkpoints/release'
        cfg = load_model_cfg(checkpoints / 'gen', checkpoints / 'dis')
        sampler = GraspGenXSampler(cfg, GRIPPER, assets_dir=str(root / 'assets'),
                                   diffusion_grasps=CANDIDATES, obb_grasps=50)
        mesh = sampler.get_gripper_info().visual_mesh
        # CAD 特征边用于实时绘图。完整网格的凸包顶点用于桌面最小距离。
        validation = json.loads((root / 'nero_adapter/validation.json').read_text())
        asset = root / 'assets/x_grippers' / GRIPPER
        fingers, edges = [], []
        for name in ('gripper_base', 'left_finger', 'right_finger'):
            part = trimesh.load_mesh(asset / 'meshes' / f'{name}.obj')
            sharp = part.face_adjacency_edges[part.face_adjacency_angles > np.deg2rad(27)]
            stride = max(1, (len(sharp) + 179) // 180)
            edges.append(part.vertices[sharp[::stride]].tolist())
            if name != 'gripper_base':
                bounds = part.bounds
                fingers.append([[np.mean(bounds[:, 0]), 0, z] for z in bounds[:, 2]])
        metadata = {
            'T_sdk_flange_from_ggx_root': validation['T_sdk_flange_from_ggx_root'],
            'tip_z_m': float(mesh.bounds[1, 2]),
            'mesh_parts_edges': edges,
            'finger_spans': fingers,
            'mesh_hull': mesh.convex_hull.vertices.tolist(),
        }
        for line in sys.stdin:
            try:
                points = np.asarray(json.loads(line), dtype=np.float32)
                started = perf_counter()
                # 官方 planner 接收世界坐标点云，内部居中再恢复。输入已经在 NERO 基座。
                poses, scores, branches, _ = run_planner_on_object(
                    points, sampler, planner='graspmoe', grasp_threshold=-1.0,
                    num_grasps=CANDIDATES, topk_num_grasps=CANDIDATES,
                )
                good = np.isfinite(scores) & np.isfinite(poses).all(axis=(1, 2))
                order = np.flatnonzero(good)[np.argsort(-scores[good], kind='stable')][:CANDIDATES]
                result = {**metadata, 'poses': poses[order].tolist(), 'scores': scores[order].tolist(),
                          'branches': [branches[i] for i in order], 'points': len(points),
                          'seconds': perf_counter() - started}
            except (RuntimeError, ValueError) as exc:
                result = {'error': str(exc)}
            reply.write(json.dumps(result, allow_nan=False) + '\n')


if __name__ == '__main__':
    worker(Path(sys.argv[1]))
