"""只读离线验算。只需 NumPy 和 0.5 的跟随码本，无需加载大模型。"""
from pathlib import Path
import json,math,re,sys
import numpy as np
here=Path(__file__).resolve().parents[1]
run=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else (here/'latest').resolve()
model=here.parent/'checkpoints/LightNav-0.5'
task=json.loads((model/'eval_config.json').read_text())['tasks']['trackvla']
bundle=model/task['action_tokenizer']['bundle_path']
m=json.loads((bundle/'manifest.json').read_text())
data=json.loads((run/'next_1.json').read_text())['data']
if m['representation']!='prior_se2_diff' or m['prior']['kind']!='episode_max':
    raise ValueError('This example uses the installed tracking checkpoint only.')
# 1. 从模型原文提取各层的动作编号，一整条轨迹对应一组编号。
pairs=re.findall(r'<act_l(\d+)_(\d+)>',data['raw_text'])
if [int(a) for a,b in pairs]!=list(range(len(m['codebook_files']))):
    raise ValueError('Missing or reordered action tokens')
ids=[int(b) for a,b in pairs]
# 2. 按编号查表，把三层残差相加，再撤销训练时的逐维权重。
z=np.zeros(m['feature_dim'],dtype=np.float32)
for idx,file in zip(ids,m['codebook_files']):
    z+=np.load(bundle/file,allow_pickle=False)[idx]
delta=(z/np.load(bundle/m['jacobian_weights_file'],allow_pickle=False)).reshape(m['horizon'],3).astype(float)
# 3. 本次 reset 没有提供自定义本体，使用已验证在训练范围内的默认值。
body=task['embodiment']
dt=m['prior']['dt_s']
v,w=body['max_lin_vel_mps'],body['max_ang_vel_radps']
for value,key in [(v,'prior_v_max_quantiles'),(w,'prior_w_max_quantiles')]:
    q=m['stats'][key]
    if not q['1']*.95<=value<=q['99']*1.05: raise ValueError('Check effective prior')
delta*=np.array([v*dt,v*dt,w*dt])
# 4. 逐步旋转再平移。每个增量在上一步的局部系，累计结果在拍摄时的机体系。
x=y=a=0.
pts=[]
for dx,dy,da in delta:
    c,s=math.cos(a),math.sin(a)
    x+=c*dx-s*dy
    y+=s*dx+c*dy
    a=(a+da+math.pi)%(2*math.pi)-math.pi
    pts.append([x,y,a])
pts=np.asarray(pts,dtype=np.float32)
stop=ids==m['stop']['codes'] or bool(np.all(np.abs(pts)<=5e-3))
if stop: pts[:]=0
if data['stop']!=stop: raise ValueError('STOP mismatch')
actual=np.array(data['actions']['actions'])
np.testing.assert_allclose(pts,actual,rtol=0,atol=1e-6)
print('PASS | RVQ',ids,'| stop',stop,'| max_abs_diff',np.max(np.abs(pts-actual)))
print('t_s,forward_m,lateral_m,yaw_rad')
for j,p in enumerate(pts,1):
    print(f'{j*dt:.1f},'+','.join(f'{x:.7f}' for x in p))
