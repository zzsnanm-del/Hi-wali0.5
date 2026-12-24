"""Host-side bridge into go2-scan-noetic. Reuses the main SCAN planner and controller."""
import fcntl
import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Thread

ROOT = Path(__file__).resolve().parent
CONTAINER = 'go2-scan-noetic'
REMOTE_DIR = '/tmp/_go2_follow'


@contextmanager
def open_scan(on_event):
    """Run scan_ros1.py inside go2-scan-noetic and yield send(payload)."""
    lock_file = ROOT / 'scan_ros1.py'
    with lock_file.open() as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        subprocess.run(['docker', 'exec', CONTAINER, 'mkdir', '-p', REMOTE_DIR], check=True)
        for name in ('follow_goal.py', 'scan_ros1.py'):
            subprocess.run(['docker', 'cp', str(ROOT / name), f'{CONTAINER}:{REMOTE_DIR}/{name}'], check=True)

        cmd = [
            'docker', 'exec', '-i',
            '-e', 'ROS_MASTER_URI=http://127.0.0.1:11323',
            '-e', 'ROS_IP=127.0.0.1',
            '-e', 'OPENBLAS_NUM_THREADS=1',
            CONTAINER, 'bash', '-c',
            f'source /opt/ros/noetic/setup.bash && source /ws/devel/setup.bash && exec python3 -Bu {REMOTE_DIR}/scan_ros1.py',
        ]
        try:
            with subprocess.Popen(
                cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, start_new_session=True,
            ) as proc:
                def reader():
                    for line in proc.stdout:
                        if line.startswith('{'):
                            on_event(json.loads(line))

                thread = Thread(target=reader, daemon=True)
                thread.start()

                def send(payload):
                    if not thread.is_alive():
                        raise RuntimeError('SCAN bridge stopped')
                    proc.stdin.write(json.dumps(payload) + '\n')
                    proc.stdin.flush()

                try:
                    yield send
                finally:
                    try:
                        proc.stdin.close()
                    except Exception:
                        pass
                    thread.join(timeout=3.0)
                    try:
                        proc.wait(timeout=5.0)
                    except subprocess.TimeoutExpired:
                        proc.terminate()
                        proc.wait(timeout=2.0)
        finally:
            subprocess.run(['docker', 'exec', CONTAINER, 'rm', '-rf', REMOTE_DIR], check=False)
