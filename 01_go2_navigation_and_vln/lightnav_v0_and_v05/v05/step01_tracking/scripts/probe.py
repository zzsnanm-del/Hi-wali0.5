"""Validate a local LightNav tracking endpoint. No robot or camera access."""
from pathlib import Path
import base64, json, time, hashlib, math,sys
from websockets.sync.client import connect
from PIL import Image

base = Path(__file__).resolve().parents[1]
run = Path(sys.argv[1]).resolve()
port = int((run/'port').read_text())
src = base.parent/'repo/mujoco_demo/vln_mujoco/assets/scenes/procthor-10k-val/thumbnails/val_2_thumbnail.jpg'
image = base64.b64encode(src.read_bytes()).decode()
target = 'Follow the person in a red shirt.'
def save(name, data):
    (run/name).write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
def check(ok, msg):
    if not ok:
        raise RuntimeError(msg)
def send(action, **data):
    t0=time.perf_counter()
    ws.send(json.dumps({'action':action,'data':data}))
    reply=json.loads(ws.recv(timeout=600))
    ms=round((time.perf_counter()-t0)*1000,2)
    name=action+('_'+str(data['seq']) if 'seq' in data else '')
    save(name+'.json',reply)
    r=reply['data']
    print(name,'rc',r.get('rc'),'roundtrip_ms',ms,r.get('msg',''),flush=True)
    check(reply['action']==action and r['rc']==0, str(reply)[:400])
    if 'seq' in data:
        check(r['seq']==data['seq'],'seq mismatch')
    return r,ms
save('input.json',{'image':str(src.relative_to(base.parent)),'width_height':Image.open(src).size,
     'sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'instruction':target,'source':'repository thumbnail, repeated twice; not a live person-following test'})
with connect(f'ws://127.0.0.1:{port}',proxy=None,ping_interval=None,close_timeout=3) as ws:
    login,_=send('login',clientId='step01-local')
    check(login['task']=='tracking' and login['horizon']==10 and math.isclose(login['waypoint_dt_s'],0.1),'wrong model config')
    send('reset',camera='pinhole')
    # An empty instruction should populate history without starting inference.
    first,_=send('next',seq=0,image=image,instruction='')
    check('actions' not in first,'buffer request ran inference')
    time.sleep(login['waypoint_dt_s'])
    pred,ms=send('next',seq=1,image=image,instruction=target)
    points=pred['actions']['actions']
    check(len(points)==10 and all(len(p)==3 and all(type(x) in (int,float) and math.isfinite(x) for x in p) for p in points),'invalid waypoint array')
    check(isinstance(pred['stop'],bool) and pred['actions']['step']==2,'invalid state')
    check(not pred['stop'] or not any(x for p in points for x in p),'stop with motion')
    check(math.isclose(pred['waypoint_dt_s'],login['waypoint_dt_s']),'dt changed')
    s=dict(task=login['task'],backend='hf/cpu',shape=[len(points),3],waypoint_dt_s=pred['waypoint_dt_s'],step=pred['actions']['step'],seq=pred['seq'],stop=pred['stop'],visible=pred.get('visible'),model_service_ms=pred.get('latency_ms'),local_roundtrip_ms=ms,first=points[0],last=points[-1])
    save('result.json',s)
    print('PASS',s)
