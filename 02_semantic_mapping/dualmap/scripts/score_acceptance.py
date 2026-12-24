"""Verify measurable acceptance criteria from the recorded run, no new motion."""
import argparse
import json
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('run',type=Path);args=p.parse_args()
run=args.run;result=json.loads((run/'acceptance-result.json').read_text())
reload=json.loads((run/'reload-validation.json').read_text())
checks={
 'chair_query':result['query']['text']=='chair' and result['query']['label']=='chair',
 'native_path':result['source']=='DualMap /action_path' and 'DualMap native' in result['query']['planner'],
 'endpoint_within_25cm':result['endpoint_error_m']<=.25,
 'facing_within_7deg':result['facing_error_rad']<=.1222,
 'within_1m_of_semantic_object_bounds':result['target_box_distance_m']<=1.,
 'physical_base_travel_at_least_25cm':result['scoring_only_true_base_path_m']>=.25,
 'stop_command':result['stop_test_passed'],
 'native_map_reloads':reload['passed'] and reload['feature_dimensions']==[512],
 'control_does_not_use_truth':result['truth_used'] is False,
}
report=dict(passed=all(checks.values()),checks=checks,run=str(run),
    note='One short synthetic scene/target acceptance. Endpoint metrics use visual estimates; physics truth is an independent scorer only.')
(run/'acceptance-validation.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
if not report['passed']:raise SystemExit(1)
