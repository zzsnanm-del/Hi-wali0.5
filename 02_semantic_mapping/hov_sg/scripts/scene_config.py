"""One scene identity for camera, physical world and saved datasets."""
import json
from pathlib import Path
ROOT=Path('/task')
def scene_config():return json.loads((ROOT/'config/active-scene.json').read_text())
def scene_id():return scene_config()['id']
if __name__=='__main__':
 import sys
 print(scene_config()[sys.argv[1]])
