"""Numerically equivalent fixed6-step CUDA graph for the retained9D policy.
No output editing; batch1/seed11 only. Fails rather than silently changing semantics.
"""
import numpy as np
import torch
from trackflow.trained_following_policy import TrainedFollowingPolicy
class GraphedFollowingPolicy:
    def __init__(self,checkpoint):
        self.base=TrainedFollowingPolicy(checkpoint);p=self.base
        if p.model_kind!='reference_history' or p.relative_free or p.use_execution_delay or p.use_previous_conditioning:raise ValueError('Graph profile qualified only for retained reference9D/no-previous checkpoint')
        self.device='cuda';self.state=torch.zeros(1,25,device='cuda');self.history=torch.zeros(1,9,10,device='cuda');self.context=torch.zeros(1,9,device='cuda');self.depth=torch.zeros(1,1,1,96,160,device='cuda');self.prev=torch.zeros(1,8,3,device='cuda');self.pm=torch.zeros(1,dtype=torch.bool,device='cuda');self.speed=torch.full((1,),p.v_cmd_mps,device='cuda');gen=torch.Generator(device='cuda').manual_seed(11);self.initial_video=torch.randn(1,48,3,6,10,device='cuda',generator=gen);self.initial_action=torch.randn(1,5,3,device='cuda',generator=gen);self.ds=[float(p.sigmas[i+1]-p.sigmas[i]) for i in range(6)];self.tids=[p.tids[i].expand(1) for i in range(6)];self.state[:,12]=1;stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(),torch.cuda.stream(stream):
            for _ in range(3):self._body()
        torch.cuda.current_stream().wait_stream(stream);torch.cuda.synchronize();self.graph=torch.cuda.CUDAGraph()
        with torch.inference_mode(),torch.cuda.graph(self.graph,stream=stream):self.output=self._body()
        torch.cuda.synchronize()
    def __getattr__(self,name):
        if name=='base':raise AttributeError(name)
        return getattr(self.base,name)
    def _body(self):
        p=self.base;cond=p.vae.encode(self.depth).float();z=self.initial_video.clone();a=self.initial_action.clone();z[:,:,:1]=cond;s=(self.state-p.sg_mean)/p.sg_std;s[:,:3]=self.state[:,:3]
        for k in range(6):
            with torch.autocast('cuda',dtype=torch.bfloat16):vp,ap=p.model(z,s,self.speed,a,self.tids[k],self.tids[k],self.prev,self.pm,target_history=self.history,reference_error_body=self.context)
            z[:,:,1:].add_(vp.float(),alpha=self.ds[k]);z[:,:,:1]=cond;a.add_(ap.float(),alpha=self.ds[k])
        free=a*p.std+p.mean;T=1.6;fixed=torch.stack([self.state[:,:3],self.state[:,:3]+self.state[:,3:6]*T/7,self.state[:,:3]+2*self.state[:,3:6]*T/7+self.state[:,6:9]*T*T/42],1);return torch.cat([fixed,free],1)
    @torch.inference_mode()
    def predict(self,depth,raw_state,target_history,seed=11,condition_latent=None,visual_features=None,previous_controls=None,previous_mask=None,measured_origin_body=None,reference_error_body=None,**kwargs):
        if seed!=11 or condition_latent is not None or reference_error_body is None:raise ValueError('Unsupported graph call')
        if previous_mask is not None and np.asarray(previous_mask).any():raise ValueError('Previous conditioning not qualified for this graph')
        if np.asarray(depth).shape!=(96,160) or np.asarray(raw_state).shape!=(25,) or np.asarray(target_history).shape!=(9,10):raise ValueError('Expected batch1 inputs')
        self.depth.copy_(torch.as_tensor(depth,device='cuda',dtype=torch.float32)[None,None,None]);self.state.copy_(torch.as_tensor(raw_state,device='cuda',dtype=torch.float32)[None]);self.history.copy_(torch.as_tensor(target_history,device='cuda',dtype=torch.float32)[None]);self.context.copy_(torch.as_tensor(reference_error_body,device='cuda',dtype=torch.float32)[None]);self.graph.replay();return self.output.cpu().numpy().copy()
