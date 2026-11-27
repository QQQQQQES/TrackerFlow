"""Frozen random-follow checkpoint inference; returns references, never controls.

Contract: pursuit goal, goal-velocity scale4, measured9x10 target history,
current depth /20m, six joint Euler steps, optional raw previous-trajectory token.
"""
from pathlib import Path
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'vendor/FlowPilot'))
from flowpilot.models.flowpilot import FlowPilotPhase2
from flowpilot.models.vae_encoder import WanVAEEncoder
from flowpilot.scheduler import FlowMatchScheduler
from trackflow.target_condition import TargetConditionedPhase2,TargetDepthConditionedPhase2,TargetVisualConditionedPhase2,ReferenceConditionedPhase2


class TrainedFollowingPolicy:
    def __init__(self, checkpoint, device="cuda"):
        self.device=device
        if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable; use device=cpu for offline checks")
        self.checkpoint=str(checkpoint)
        delta=torch.load(checkpoint,map_location='cpu',weights_only=True)
        source=Path(delta['source_checkpoint'])
        source=source if source.is_absolute() else ROOT/source
        if not source.exists():
            # Imported checkpoints may retain a path from the machine that
            # produced them. The portable location is the documented one.
            fallback=ROOT/'assets/weights/phase2.pt'
            if not fallback.exists():
                raise FileNotFoundError(
                    f"Phase 2 base checkpoint not found at {source} or {fallback}; "
                    "run tools.import_assets first")
            source=fallback
        self.v_cmd_mps=float(delta['protocol']['v_cmd_mps']) if delta['protocol'].get('schema')in ['masked_snapshot_phase2_cache_v1','reference_snapshot_phase2_cache_v1'] else 6.
        if not 0<self.v_cmd_mps<=10:raise ValueError('Invalid checkpoint reference speed cap')
        self.use_execution_delay=bool(delta['protocol'].get('execution_delay_condition',False))
        self.relative_free=bool(delta['protocol'].get('relative_free_coefficients',False))
        self.use_previous_conditioning=delta['protocol'].get('prev_condition')=='previous_prediction_body'
        self.use_measured_origin=bool(delta['protocol'].get('use_measured_origin',False))
        self.use_current_imu=delta['protocol'].get('acceleration_source')=='sim_world_imu'
        assert delta['protocol']['goal_mode'] in ['pursuit','radial_standoff'] and delta['goal_velocity_scale']==4.
        assert delta['freeze'] in ['none','video'] and delta['model_kind'] in ['target_history','target_depth','target_visual','reference_history']
        b=FlowPilotPhase2(num_layers=12,d_video=512,d_action=256,num_heads=8,ffn_dim_video=2048,ffn_dim_action=1024,z_dim=48,num_actions=5,latent_t=3,grid_h=6,grid_w=10)
        b.load_state_dict(torch.load(source,map_location='cpu',weights_only=True)['model'],strict=True)
        self.model_kind=delta['model_kind'];self.model=ReferenceConditionedPhase2(b,include_execution_delay=self.use_execution_delay) if self.model_kind=='reference_history' else TargetVisualConditionedPhase2(b) if self.model_kind=='target_visual' else TargetDepthConditionedPhase2(b) if self.model_kind=='target_depth' else TargetConditionedPhase2(b)
        expected=set()
        for name in dict(self.model.named_parameters()):
            native=name[len('backbone.'):] if name.startswith('backbone.') else name
            frozen=delta['freeze']=='video' and (native.startswith(('patch_embed.','video_time_embedder.','video_output_head.')) or '.video_block.' in native)
            if not frozen:expected.add(name)
        assert expected==set(delta['trainable_state'])
        loaded=self.model.load_state_dict(delta['trainable_state'],strict=False);assert not loaded.unexpected_keys
        self.model=self.model.to(self.device).eval();self.model.requires_grad_(False)
        self.vae=WanVAEEncoder(str(ROOT/'assets/weights/Wan2.2_VAE.pth'), device=self.device, dtype=torch.bfloat16 if self.device=='cuda' else torch.float32).eval()
        sg=torch.load(ROOT/'weights/action_stats.pt',map_location='cpu',weights_only=True)
        self.sg_mean=sg['sg_mean'].clone().to(self.device);self.sg_std=sg['sg_std'].clone().to(self.device)
        self.sg_mean[19:22]=0;self.sg_std[19:22]=4
        stats=torch.load(ROOT/'weights/coeff_stats.pt',map_location='cpu',weights_only=True)
        self.mean,self.std=stats['free_mean'].to(self.device),stats['free_std'].to(self.device)
        self.scheduler=FlowMatchScheduler(shift=5.);self.sigmas=self.scheduler.inference_sigmas(6).to(self.device);self.tids=(torch.linspace(1,0,7).to(self.device)*999).long()

    @torch.inference_mode()
    def predict(self, depth, raw_state, target_history, seed=11, condition_latent=None, visual_features=None, previous_controls=None, previous_mask=None, measured_origin_body=None, reference_error_body=None, denoising_steps=None,execution_delay_s=None):
        state=torch.as_tensor(raw_state,dtype=torch.float32,device=self.device)
        history=torch.as_tensor(target_history,dtype=torch.float32,device=self.device)
        if state.ndim==1:state=state[None];history=history[None]
        n=len(state);assert state.shape==(n,25) and history.shape==(n,9,10)
        prev=torch.zeros(n,8,3,device=self.device) if previous_controls is None else torch.as_tensor(previous_controls,dtype=torch.float32,device=self.device).reshape(n,8,3)
        pm=torch.zeros(n,dtype=torch.bool,device=self.device) if previous_controls is None else torch.ones(n,dtype=torch.bool,device=self.device) if previous_mask is None else torch.as_tensor(previous_mask,dtype=torch.bool,device=self.device).reshape(n)
        assert torch.isfinite(prev).all()
        if condition_latent is None:
            d=torch.as_tensor(depth,dtype=torch.float32,device=self.device)
            if d.ndim==2:d=d[None]
            assert d.shape==(n,96,160)
            condition_latent=self.vae.encode(d[:,None,None]).float()
        else:condition_latent=torch.as_tensor(condition_latent,device=self.device,dtype=torch.float32)
        assert condition_latent.shape==(n,48,1,6,10)
        gen=torch.Generator(device=self.device).manual_seed(seed)
        z=torch.randn(n,48,3,6,10,device=self.device,generator=gen);z[:,:,:1].copy_(condition_latent)
        action=torch.randn(n,5,3,device=self.device,generator=gen);normalized=(state-self.sg_mean)/self.sg_std
        if self.model_kind=='reference_history':normalized[:,:3]=state[:,:3]
        if self.use_measured_origin:
            if measured_origin_body is None:
                raise ValueError('measured body origin is required by this checkpoint')
            offset=torch.as_tensor(measured_origin_body,dtype=torch.float32,device=state.device).reshape(n,3)
            if not torch.isfinite(offset).all():
                raise ValueError('nonfinite measured body origin')
            normalized[:, :3]=offset  # one metre per unit; physical curve still uses raw state
        extra={'depth_m':torch.as_tensor(depth,dtype=torch.float32,device=self.device).reshape(n,96,160)*20} if self.model_kind=='target_depth' else {}
        if self.model_kind=='target_visual':extra={'visual_features':torch.as_tensor(visual_features,dtype=torch.float32,device=self.device).reshape(n,960)}
        if self.model_kind=='reference_history':
            if reference_error_body is None:raise ValueError('Explicit measured-reference PVA error required')
            extra={'reference_error_body':torch.as_tensor(reference_error_body,dtype=torch.float32,device=self.device).reshape(n,9)}
        if self.use_execution_delay:
            if execution_delay_s is None:raise ValueError('Execution delay is required by this checkpoint')
            delay=torch.as_tensor(execution_delay_s,dtype=torch.float32,device=self.device).reshape(-1)
            if delay.numel()==1:delay=delay.expand(n)
            extra['execution_delay_s']=delay
        steps=6 if denoising_steps is None else int(denoising_steps)
        if steps not in [2,3,6]:raise ValueError('Validated benchmark choices are2,3,6steps only')
        if not hasattr(self,'_step_schedules'):self._step_schedules={6:(self.sigmas,self.tids)}
        if steps not in self._step_schedules:self._step_schedules[steps]=(self.scheduler.inference_sigmas(steps).to(self.device),(torch.linspace(1,0,steps+1).to(self.device)*999).long())
        sigmas,tids=self._step_schedules[steps]
        for step in range(steps):
            t=tids[step].expand(n)
            with torch.autocast(self.device,dtype=torch.bfloat16):
                vp,ap=self.model(z,normalized,torch.full((n,),self.v_cmd_mps,device=self.device),action,t,t,
                    prev,pm,target_history=history,**extra)
            ds=float(sigmas[step+1]-sigmas[step]);z[:,:,1:].add_(vp.float(),alpha=ds);z[:,:,:1].copy_(condition_latent);action.add_(ap.float(),alpha=ds)
        free=(action*self.std+self.mean).cpu().numpy();s=state.cpu().numpy();T=1.6
        if self.relative_free:free=free+s[:,None,:3]
        fixed=np.stack([s[:,:3],s[:,:3]+s[:,3:6]*T/7,s[:,:3]+2*s[:,3:6]*T/7+s[:,6:9]*T*T/42],1)
        return np.concatenate([fixed,free],axis=1)
