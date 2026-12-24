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
model.config.output_features['action'].shape=(8,)
model.config.resize_imgs_with_padding=(256,256)
model=model.cuda().eval()
tokenizer=AutoTokenizer.from_pretrained('HuggingFaceTB/SmolVLM2-500M-Video-Instruct',local_files_only=True)
tok=tokenizer([s.strip()+'\n' for s in d['tasks']],max_length=48,padding='max_length',truncation=True,return_tensors='pt')
print('loaded',model.config.action_feature.shape,model.config.chunk_size)
cuda=lambda a:torch.as_tensor(a,device='cuda')
x,y=cuda(d['x']),cuda(d['y'])
xm=x[train].mean(0);xs=x[train].std(0).clamp_min(1e-5)
ym=y[train].mean((0,1));ys=y[train].std((0,1)).clamp_min(1e-5)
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
before=evaluate()
report={'before':metric(before),'hold_state':metric((x[test,None,:]-ym)/ys),'mean_action':metric(torch.zeros_like(before))}
print(report)
opt=torch.optim.AdamW(list(params.values()),lr=0.0004)
rng=np.random.default_rng(7)
losses=[]
for i in range(80):
 ix=rng.choice(train,4,replace=False)
 b=batch(ix);b['action']=truth[ix]
 opt.zero_grad(set_to_none=True)
 loss,_=model(b);assert loss.isfinite()
 loss.backward()
 torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
 opt.step()
 losses.append(loss.item())
 if i%10==0:print(i,round(loss.item(),5),round(time.monotonic()-start,1))
after=evaluate()
save_file({n:p.detach().cpu().contiguous() for n,p in params.items()},'adapter.safetensors')
save_file(dict(xm=xm.cpu(),xs=xs.cpu(),ym=ym.cpu(),ys=ys.cpu()),'stats.safetensors')
with torch.no_grad():
 for p in params.values():p.zero_()
 model.load_state_dict(load_file('adapter.safetensors'),strict=False)
restored=evaluate()
torch.testing.assert_close(after,restored,rtol=1e-4,atol=1e-5)
report.update(after=metric(restored),reload_max_diff=(after-restored).abs().max().item(),steps=len(losses),elapsed_s=time.monotonic()-start,peak_gpu_GiB=torch.cuda.max_memory_allocated()/2**30)
np.savez('predictions.npz',before=(before*ys+ym).cpu().numpy(),after=(restored*ys+ym).cpu().numpy(),truth=y[test].cpu().numpy(),loss=losses)
Path('metrics.json').write_text(json.dumps(report,indent=2))
print('DONE',report)
