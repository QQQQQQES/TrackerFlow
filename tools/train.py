"""Actual-state snapshot fine-tuning, source-group split, isolated checkpoint."""
from pathlib import Path
import json,sys,time,gc,math,hashlib
import cv2,numpy as np,torch
root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root),str(root/'vendor/FlowPilot')]
import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--dataset',type=Path,default=root/'examples/pilot')
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--parent',type=Path,default=root/'weights/student.pt')
parser.add_argument('--steps',type=int,default=200)
parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
args=parser.parse_args()
if args.steps<1:parser.error('--steps must be positive')
device=args.device
from trackflow.trained_following_policy import TrainedFollowingPolicy
from trackflow.reference_frame_contract import reference_condition
from trackflow.depth_contract import depth_mm_to_inputs
from trackflow.flow_objective import prepare_joint_flow,masked_joint_flow_loss
from trackflow.snapshot_data import load_snapshot
out=args.output.resolve();out.mkdir(parents=True,exist_ok=False);data_root=args.dataset.resolve()
torch.set_num_threads(3);torch.manual_seed(271127);rng=np.random.default_rng(271127)
parent=args.parent.resolve()
p=TrainedFollowingPolicy(parent,device=device)
p.model.requires_grad_(False)
modules=[p.model.target_encoder,p.model.backbone.state_action_encoder.state_encoder,p.model.backbone.action_decoder,p.model.backbone.layers[-1].action_block]
for m in modules:m.requires_grad_(True)
params=[q for q in p.model.parameters() if q.requires_grad]
samples=[];encoded=[]
for row in json.loads((data_root/'report.json').read_text()):
 if not row['action_eligible']:continue
 folder=data_root/row['window'];sample=load_snapshot(folder)
 raw=sample['raw'];h=sample['history'];ctrl=sample['controls'];frames=sample['depth_video']
 with torch.no_grad():
  v=p.vae.encode(torch.tensor(frames,device=device)[None,:,None]).float()
  current=p.vae.encode(torch.tensor(frames[0],device=device)[None,None,None]).float()
 assert v.shape==(1,48,3,6,10) and float(abs(current-v[:,:,:1]).max())<1e-4
 encoded.append(v[0].cpu());samples.append(dict(**row,raw=raw,history=h,controls=ctrl))
 print('encoded',row['window'],flush=True)
# Release the frozen VAE during training. Runtime constructs it again from original source.
p.vae.vae.model.to('cpu');gc.collect();torch.cuda.empty_cache()
latent=torch.stack(encoded).to(device);raw=torch.tensor(np.stack([s['raw'] for s in samples]),device=device)
s=(raw-p.sg_mean)/p.sg_std;s[:,:3]=raw[:,:3]
h=torch.tensor(np.stack([s['history'] for s in samples]),device=device);c=torch.tensor(np.stack([s['controls'] for s in samples]),device=device)
train=[i for i,r in enumerate(samples) if r['source_group']=='route1'];val=[i for i,r in enumerate(samples) if r['source_group']=='route3'];assert train and val
clean=(c[:,3:]-p.mean)/p.std
def infer(ids,grad=False):
 b=len(ids);gen=torch.Generator(device=device).manual_seed(11)
 video=torch.randn(1,48,3,6,10,device=device,generator=gen).expand(b,-1,-1,-1,-1).clone()
 action=torch.randn(1,5,3,device=device,generator=gen).expand(b,-1,-1).clone();video[:,:,:1]=latent[ids,:,:1]
 for k in range(6):
  ti=p.tids[k].expand(b);ds=float(p.sigmas[k+1]-p.sigmas[k])
  with torch.set_grad_enabled(grad and k>=4):
   with torch.autocast(device,dtype=torch.bfloat16):
    vp,ap=p.model(video,s[ids],raw.new_full((b,),p.v_cmd_mps),action,ti,ti,raw.new_zeros(b,8,3),torch.zeros(b,dtype=torch.bool,device=device),target_history=h[ids],reference_error_body=raw.new_zeros(b,9))
   action=action+ds*ap.float();video=torch.cat([latent[ids,:,:1],video[:,:,1:]+ds*vp.float()],2)
 return torch.cat([c[ids,:3],action*p.std+p.mean],1)
u=torch.linspace(0,1,49,device=device);B=torch.stack([math.comb(7,k)*(1-u)**(7-k)*u**k for k in range(8)],1)
un=torch.linspace(0,.12,13,device=device)/1.6
A=torch.stack([math.comb(5,k)*(1-un)**(5-k)*un**k for k in range(6)],1)*42/1.6**2
def imitation(pred,ids):
 diff=pred-c[ids];pos=B@diff;acc=A@torch.diff(diff,n=2,dim=1)
 return pos.square().mean()+.3*acc.square().mean()
@torch.no_grad()
def metrics(ids):
 pred=torch.cat([infer([i]) for i in ids]);pos=B@(pred-c[ids]);acc=A@torch.diff(pred-c[ids],n=2,dim=1)
 return dict(mean_position_m=float(torch.linalg.vector_norm(pos,dim=-1).mean()),prefix_acceleration_error=float(torch.linalg.vector_norm(acc,dim=-1).mean()))
protocol=dict(parent=str(parent),seed=271127,train_windows=[samples[i]['window'] for i in train],validation_windows=[samples[i]['window'] for i in val],source_split='route1 train; route3 validation; no independent offline test',history_span_s=.4,target_source='causal truth',teacher_future_known=True,steps=args.steps,lr=1e-5)
(out/'protocol.json').write_text(json.dumps(protocol,indent=2))
start={'train':metrics(train),'validation':metrics(val)};print('baseline',start,flush=True)
opt=torch.optim.AdamW(params,lr=1e-5)
trace=[];best=float('inf')
def save():
 packet=torch.load(parent,map_location='cpu',weights_only=True)
 weights=dict(p.model.named_parameters());packet['trainable_state']={name:weights[name].detach().cpu().clone() for name in packet['trainable_state']}
 packet['source_checkpoint']='assets/weights/phase2.pt'
 packet['protocol'].update(history_span_s=.4,last_finetune_steps=args.steps,last_finetune_lr=1e-5)
 packet['diagnostic_only']=True;torch.save(packet,out/'student.pt')
for step in range(args.steps+1):
 if step%25==0 or step==args.steps:
  met=metrics(val);score=met['mean_position_m']+.1*met['prefix_acceleration_error'];trace.append(dict(step=step,**met))
  if score<best:best=score;save()
  print('validation',trace[-1],flush=True);(out/'trace.json').write_text(json.dumps(trace,indent=2))
 if step==args.steps:break
 ids=rng.choice(train,1,replace=False).tolist()
 opt.zero_grad(set_to_none=True)
 if step%2:
  pred=infer(ids,True);loss=imitation(pred,ids);kind='sampled_trajectory'
 else:
  b=len(ids);tv=torch.randint(1,1000,(b,),device=device);ta=torch.randint(1,1000,(b,),device=device)
  f=prepare_joint_flow(latent[ids],clean[ids],torch.randn_like(latent[ids,:,1:]),torch.randn_like(clean[ids]),tv,ta,p.scheduler)
  with torch.autocast(device,dtype=torch.bfloat16):
   vp,ap=p.model(f['video_input'],s[ids],raw.new_full((b,),p.v_cmd_mps),f['coeff_input'],tv,ta,raw.new_zeros(b,8,3),torch.zeros(b,dtype=torch.bool,device=device),target_history=h[ids],reference_error_body=raw.new_zeros(b,9))
  # Frozen video expert, action objective only for this bounded baseline.
  loss=masked_joint_flow_loss(vp,ap,f,torch.ones(b,device=device),torch.ones(b,device=device),video_weight=0)['action'];kind='flow_action'
 assert torch.isfinite(loss)
 loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step()
 with (out/'loss.jsonl').open('a') as log:log.write(json.dumps(dict(step=step+1,kind=kind,loss=float(loss.detach()),gradient_norm=float(norm)))+'\n')
end={'train':metrics(train),'validation':metrics(val)}
(out/'report.json').write_text(json.dumps(dict(before=start,last=end,best_validation_score=best,optimizer_steps=args.steps,training_eligible_windows=len(train),validation_windows=len(val)),indent=2))
print('done',end,flush=True)
