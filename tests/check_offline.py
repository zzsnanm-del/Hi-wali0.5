"""Run only selected CPU tests. No hardware, downloaded weights or robot commands."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
nav = root / '01_go2_navigation_and_vln'
vln = nav / 'lightnav_v0_and_v05'
groups = [
    (vln / 'v0', ['test_contract']),
    (vln / 'v05/jetson_client', ['test_offline']),
    (nav / 'following_and_planning/follow',
     ['test_motion', 'test_follow_goal', 'test_footprint', 'test_recognition']),
    (root / '02_semantic_mapping/dualmap/scripts',
     ['test_map_settings', 'test_map_management', 'test_three_view']),
    (root / '03_3d_reconstruction_and_3dgs/3dgs_artifact_filtering', ['test_geometry']),
    (root / '04_real2sim_simulation/lab706_isaac_sim', ['test_archive']),
    (root / '05_extensions_arm_and_inspection/tests', ['test_offline_schemas']),
]

if __name__ == '__main__':
    for directory, modules in groups:
        print(directory.relative_to(root), flush=True)
        env = os.environ.copy()
        if directory.name == 'v0':
            env['PYTHONPATH'] = os.pathsep.join(filter(None, [
                str(directory / 'src'), str(directory / 'tests'), env.get('PYTHONPATH')]))
        subprocess.run([sys.executable, '-B', '-m', 'unittest', *modules],
                       env=env, cwd=directory, check=True)

