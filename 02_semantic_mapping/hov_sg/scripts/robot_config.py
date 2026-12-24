"""Resolve only workspace-owned locomotion assets; shared sources remain read-only."""
import json
from pathlib import Path
ROOT=Path('/task')
def active_robot():
 data=json.loads((ROOT/'config/active-robot.json').read_text())
 result={key:(ROOT/value).resolve() for key,value in data.items() if key in ('scene','policy')}
 for key,path in result.items():
  if not path.is_relative_to(ROOT) or not path.exists():raise ValueError(f'Invalid owned robot asset: {key}')
 if set(result)!= {'scene','policy'}:raise ValueError('Both scene and policy are required')
 return result
def locomotion_mode():
 try:mode=json.loads((ROOT/'state/locomotion-mode.json').read_text())['mode']
 except (OSError,ValueError,KeyError):mode='pie'
 return mode if mode in ('pie','legacy') else 'pie'
if __name__=='__main__':
 import sys
 print(active_robot()[sys.argv[1]])
