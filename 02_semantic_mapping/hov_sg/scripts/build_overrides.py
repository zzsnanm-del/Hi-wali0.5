"""Emit only validated numeric original config overrides, one argv item per line."""
import json,sys
from map_settings import validate,DEFAULTS
values={**DEFAULTS['mapping'],**validate('mapping',json.load(open(sys.argv[1])))}
for key,value in values.items():
 prefix='models.sam' if key in ('points_per_side','pred_iou_thresh','stability_score_thresh') else 'pipeline'
 print(f'{prefix}.{key}={value}')
