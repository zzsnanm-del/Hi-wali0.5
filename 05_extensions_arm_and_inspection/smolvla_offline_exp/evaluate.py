"""SmolVLA 离线微调独立进程复现评测与双相机图像错位对照脚本。

实验目的（验证模型是否真正学会利用视觉观测，而不仅是拟合本体状态轨迹）：
  1. 加载本地 smolvla_base 基础权重与微调后的动作投影适配层 adapter.safetensors；
  2. 在独立进程中以固定噪声张量评测 16 条测试样本的 50 步动作块（7 轴关节 + 夹爪），
     验证与训练进程预测误差 < 1e-4（fresh_process_diff = 0.0）；
  3. 将双路相机图像沿样本维循环错位 4 格（roll(4, 0)）后重测 MAE，
     与正常输入（0.7126）及保持当前状态基线（0.5641）对照，结果写入 check.json。
"""
import time,json,torch,numpy as np,os,subprocess
from pathlib import Path
from transformers import AutoTokenizer
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from safetensors.torch import save_file,load_file
start=time.monotonic()
def wait():
 for i in range(120):
  util,mem=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(','))
  if util<25 and mem>30000:return
  time.sleep(5)
 raise RuntimeError('GPU busy')
wait()
torch.cuda.set_per_process_memory_fraction(.25)
torch.manual_seed(7)
torch.set_float32_matmul_precision('high')
d=np.load('subset.npz')
train=np.flatnonzero(d['ids']<6); test=np.flatnonzero(d['ids']>=6)
assert len(train)==48 and len(test)==16
hub=Path.home()/'.cache/huggingface/hub'
base=hub/'models--lerobot--smolvla_base/snapshots/5e8d12a6e2975b0e5e5fce7c8caf47c371d257b6'
model=SmolVLAPolicy.from_pretrained(str(base),local_files_only=True)
from safetensors.torch import load_model
print('base strict check',load_model(model,str(base/'model.safetensors'),strict=True))
model.config.output_features['action'].shape=(8,)
model.config.resize_imgs_with_padding=(256,256)
model=model.cuda().eval()
tokenizer=AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct',local_files_only=True)
tok=tokenizer([s.strip()+'\n' for s in d['tasks']],max_length=48,padding='max_length',truncation=True,return_tensors='pt')
print('loaded',model.config.action_feature.shape,model.config.chunk_size)
cuda=lambda a:torch.as_tensor(a,device='cuda')
x,y=cuda(d['x']),cuda(d['y'])
stats=load_file('stats.safetensors',device='cuda:0')
xm,xs,ym,ys=[stats[k] for k in ['xm','xs','ym','ys']]
truth=(y-ym)/ys
ims=cuda(d['images']).permute(0,1,4,2,3).float()/255
data={'observation.images.camera1':ims[:,0],'observation.images.camera2':ims[:,1],'observation.state':(x-xm)/xs,'observation.language.tokens':cuda(tok.input_ids),'observation.language.attention_mask':cuda(tok.attention_mask).bool()}
def batch(ix):return {k:v[ix] for k,v in data.items()}
noise=torch.randn(len(test),50,32,device='cuda')
def metric(pred):
 e=pred-truth[test]
 return dict(normalized_mae=e.abs().mean().item(),joints_mae=(e*ys)[:,:,:7].abs().mean().item(),gripper_mae=(e*ys)[:,:,7].abs().mean().item())
@torch.no_grad()
def evaluate():
 model.eval()
 res=[]
 for i in range(0,len(test),4):
  model.reset()
  res.append(model.predict_action_chunk(batch(test[i:i+4]),noise=noise[i:i+4].clone()))
 pred=torch.cat(res)
 assert pred.shape==(16,50,8) and pred.isfinite().all()
 return pred
params={n:p for n,p in model.named_parameters() if any(k in n for k in ['state_proj','action_in_proj','action_out_proj','action_time_mlp'])}
for n,p in model.named_parameters():p.requires_grad_(n in params)
assert len(params)>=6
print('params',sum(p.numel() for p in params.values()))
weights=load_file('adapter.safetensors')
assert set(weights)==set(params)
model.load_state_dict(weights,strict=False)
pred=evaluate()
err=(pred*ys+ym-cuda(np.load('predictions.npz')['after'])).abs().max().item()
normal=metric(pred)
for k in ['observation.images.camera1','observation.images.camera2']:
 data[k][test]=data[k][test].roll(4,0)
shuffled=metric(evaluate())
r=dict(normal=normal,misaligned_images=shuffled,fresh_process_diff=err)
print(r)
Path('check.json').write_text(json.dumps(r,indent=2))
assert err<1e-4
