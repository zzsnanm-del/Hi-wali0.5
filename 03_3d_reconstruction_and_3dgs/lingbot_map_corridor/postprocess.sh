#!/bin/bash
set -euo pipefail
/opt/venv/bin/python -u - <<'PY'
from pathlib import Path
import json,time
root=Path('/output')
print('Waiting for complete native predictions',flush=True)
for _ in range(240):
    summary=root/'summary.json';manifest=root/'run_manifest.json'
    if summary.exists() and json.loads(summary.read_text()).get('status')=='complete':break
    if manifest.exists() and json.loads(manifest.read_text()).get('status')=='failed':raise RuntimeError('Native inference failed; export cancelled')
    time.sleep(10)
else:raise TimeoutError('No complete predictions after 40 minutes')
print('Native predictions complete; starting QA and all-pixel export',flush=True)
PY
/opt/venv/bin/python -u /base_tools/check_output.py
/opt/venv/bin/python -u /base_tools/pose_audit.py
/opt/venv/bin/python -u /base_tools/export_cameras.py
/opt/venv/bin/python -u /tools/export_dense.py
echo POSTPROCESS_COMPLETE
