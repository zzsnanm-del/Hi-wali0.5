"""Host-side integration check: actual native CLIP queries -> native graph route -> Go2."""
import json,time,urllib.request,math
from pathlib import Path
ROOT=Path(str(Path.home() / 'software/hovsg-go2-sim-20261019'));STATE=ROOT/'state'
def read(path):return json.loads(path.read_text())
def command(command,**data):
 request=urllib.request.Request('http://127.0.0.1:18982/api/command',data=json.dumps(dict(command=command,**data)).encode(),headers={'Content-Type':'application/json'})
 return json.load(urllib.request.urlopen(request,timeout=5))
def state():return json.load(urllib.request.urlopen('http://127.0.0.1:18982/api/state',timeout=5))
def enqueue(data):
 name=str(time.time_ns())+'-acceptance';p=STATE/'model-commands'/(name+'.json');tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(data));tmp.replace(p)
 deadline=time.monotonic()+90
 while time.monotonic()<deadline:
  if p.with_suffix('.done').exists():return read(STATE/'model-status.json').get('error','')
  time.sleep(.25)
 raise TimeoutError('Native model command timed out')
command('stop');report=dict(queries=[],plan_attempts=[],navigation_executed=False,navigation_arrived=False)
for obj,room in [('chair','office'),('table',''),('desk chair',''),('bookshelf',''),('desk',''),('filing cabinet','')]:
 error=enqueue(dict(type='query',object=obj,room=room))
 if error:raise RuntimeError(error)
 q=read(STATE/'query-result.json');assert q['candidates'];report['queries'].append(q)
 print('QUERY',obj,room,[(x['id'],x['name']) for x in q['candidates']],flush=True)
graph=read(STATE/'graph-display.json');geometry={o['id']:o for o in graph['objects']}
live=state();assert live['connected'];start=[row[3] for row in live['base_pose']][:2]
candidates={c['id']:c for q in report['queries'] for c in q['candidates']}
candidates=sorted([c for c in candidates.values() if any(word in c['name'].lower() for word in ['chair','table','shelf','book','cabinet','desk']) and geometry[c['id']]['bounds'][1][2]-geometry[c['id']]['bounds'][0][2]>.15],key=lambda c:math.dist(c['center'][:2],start))
report['demo_candidate_selection']='Choose a volumetric chair/table candidate from actual native CLIP results; no semantic labels supplied to the model'
selected=None
for c in candidates:
 error=enqueue(dict(type='plan',object_id=c['id']))
 p=read(STATE/'planned-route.json');length=sum(math.dist(a[:2],b[:2]) for a,b in zip(p.get('path',[]),p.get('path',[])[1:]))
 report['plan_attempts'].append(dict(id=c['id'],name=c['name'],error=error,path_length_m=length))
 print('PLAN',c['id'],length,error,flush=True)
 if not error and .5<=length<=7.0:selected=p;break
if selected:
 report['plan']=selected;command('follow');report['navigation_executed']=True
 deadline=time.monotonic()+150
 try:
  while time.monotonic()<deadline:
   time.sleep(1);s=state()
   if s['reason']=='arrived':report['navigation_arrived']=True;break
   if not s['connected'] or s['reason'] in ['depth_stop','sensor_error']:break
  report['navigation_final_state']=s
  if (STATE/'navigation-result.json').exists():
   result=read(STATE/'navigation-result.json')
   if result.get('plan_id')==selected['id']:report['navigation_result']=result
   else:report['stale_result_ignored']=True
 finally:command('stop')
else:report['navigation_failure']='No short, clearance-valid route among actual CLIP candidates'
(ROOT/'docs/query-navigation-validation.json').write_text(json.dumps(report,indent=2,ensure_ascii=False));print(json.dumps({k:v for k,v in report.items() if k not in ['navigation_final_state','queries','plan']},indent=2,ensure_ascii=False))
