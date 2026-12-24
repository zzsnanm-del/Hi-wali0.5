#!/bin/bash
set -euo pipefail
/opt/venv/bin/python -u - <<'PY'
from pathlib import Path
import json,time
r=Path('/output')
print('Waiting for complete windowed predictions',flush=True)
for _ in range(360):
    if (r/'summary.json').exists() and json.loads((r/'summary.json').read_text()).get('status')=='complete':break
    if (r/'run_manifest.json').exists() and json.loads((r/'run_manifest.json').read_text()).get('status')=='failed':raise RuntimeError('Windowed inference failed; no export')
    time.sleep(10)
else:raise TimeoutError('No complete predictions after 60 minutes')
PY
/opt/venv/bin/python -u /base_tools/check_output.py
/opt/venv/bin/python -u /base_tools/pose_audit.py
/opt/venv/bin/python -u /base_tools/export_cameras.py
/opt/venv/bin/python -u - <<'PY'
from pathlib import Path
import numpy as np,json
r=Path('/output');a=json.loads((r/'pose_convention_audit.json').read_text())['summary']
assert a['saved_as_w2c']['median_pair_depth_relative_error']<a['saved_as_c2w']['median_pair_depth_relative_error'],'Extrinsic convention requires review before export'
m=np.load(r/'predictions/meta.npz');s=m['chunk_scales'];assert np.isfinite(s).all() and (s>0).all()
print('WINDOW_ALIGNMENT_CHECK',json.dumps({'windows':int(s.size),'scale_min_max':[float(s.min()),float(s.max())],'pose_direction':'saved W2C validated with cross-frame reprojection'}),flush=True)
PY
/opt/venv/bin/python -u /tools/export_dense.py
echo WINDOWED_POSTPROCESS_COMPLETE
