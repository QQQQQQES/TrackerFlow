"""Minimal history-only extension, preserving original coefficient token layout.
No auxiliary heads, RGB branch or 49-token replacement. Zero init is exact native.
"""
import torch
from torch import nn

class TargetConditionedPhase2(nn.Module):
    def __init__(self,backbone):
        super().__init__();self.backbone=backbone
        self.target_encoder=nn.Sequential(nn.Linear(90,128),nn.SiLU(),nn.Linear(128,backbone.d_action))
        nn.init.zeros_(self.target_encoder[-1].weight);nn.init.zeros_(self.target_encoder[-1].bias)
    def forward(self,video,state_goal,v_cmd,coeff,t_video,t_action,prev,prev_mask,*,target_history):
        if target_history.shape[1:]!=(9,10):raise ValueError('target history must be [B,9,10]')
        b=self.backbone;v=b._tokenize(video);a=b.state_action_encoder(state_goal,v_cmd,coeff,prev,prev_mask)
        delta=self.target_encoder(target_history.flatten(1));a=torch.cat([a[:,:1]+delta[:,None],a[:,1:]],1)
        tv,av=b.video_time_embedder(t_video);ta,aa=b.action_time_embedder(t_action)
        for layer in b.layers:v,a=layer(v,a,av,aa,(b.rope_cos,b.rope_sin),num_video_tokens=b.num_video_tokens)
        return b.video_output_head(v,tv),b.action_decoder(a,ta)

class TargetDepthConditionedPhase2(TargetConditionedPhase2):
    """Ablation: raw current depth/validity adds geometry to the action state token."""
    def __init__(self,backbone):
        super().__init__(backbone)
        self.geometry_encoder=nn.Sequential(nn.Conv2d(2,16,5,stride=2,padding=2),nn.SiLU(),nn.Conv2d(16,32,3,stride=2,padding=1),nn.SiLU(),nn.Conv2d(32,64,3,stride=2,padding=1),nn.SiLU(),nn.AdaptiveAvgPool2d((3,5)),nn.Flatten(),nn.Linear(960,256),nn.SiLU(),nn.Linear(256,backbone.d_action))
        nn.init.zeros_(self.geometry_encoder[-1].weight);nn.init.zeros_(self.geometry_encoder[-1].bias)
    def forward(self,video,state_goal,v_cmd,coeff,t_video,t_action,prev,prev_mask,*,target_history,depth_m):
        if depth_m.ndim!=3 or depth_m.shape[1:]!=(96,160):raise ValueError('current depth must be B96x160 metres')
        if target_history.shape[1:]!=(9,10):raise ValueError('target history must be B9x10')
        b=self.backbone;v=b._tokenize(video);a=b.state_action_encoder(state_goal,v_cmd,coeff,prev,prev_mask)
        valid=torch.isfinite(depth_m)&(depth_m>0);depth=torch.nan_to_num(depth_m,nan=0.).clamp(0,20)/20
        geometry=self.geometry_encoder(torch.stack([depth,valid.float()],1));delta=self.target_encoder(target_history.flatten(1))+geometry
        a=torch.cat([a[:,:1]+delta[:,None],a[:,1:]],1);tv,av=b.video_time_embedder(t_video);ta,aa=b.action_time_embedder(t_action)
        for layer in b.layers:v,a=layer(v,a,av,aa,(b.rope_cos,b.rope_sin),num_video_tokens=b.num_video_tokens)
        return b.video_output_head(v,tv),b.action_decoder(a,ta)

class TargetVisualConditionedPhase2(TargetConditionedPhase2):
    """Frozen detector visual backbone features, never teacher action outputs."""
    def __init__(self,backbone):
        super().__init__(backbone)
        self.visual_encoder=nn.Sequential(nn.LayerNorm(960),nn.Linear(960,256),nn.SiLU(),nn.Linear(256,backbone.d_action))
        nn.init.zeros_(self.visual_encoder[-1].weight);nn.init.zeros_(self.visual_encoder[-1].bias)
    def forward(self,video,state_goal,v_cmd,coeff,t_video,t_action,prev,prev_mask,*,target_history,visual_features):
        if visual_features.shape[1:]!=(960,):raise ValueError('visual backbone feature must be B960')
        b=self.backbone;v=b._tokenize(video);a=b.state_action_encoder(state_goal,v_cmd,coeff,prev,prev_mask)
        delta=self.target_encoder(target_history.flatten(1))+self.visual_encoder(visual_features)
        a=torch.cat([a[:,:1]+delta[:,None],a[:,1:]],1);tv,av=b.video_time_embedder(t_video);ta,aa=b.action_time_embedder(t_action)
        for layer in b.layers:v,a=layer(v,a,av,aa,(b.rope_cos,b.rope_sin),num_video_tokens=b.num_video_tokens)
        return b.video_output_head(v,tv),b.action_decoder(a,ta)

class ReferenceConditionedPhase2(TargetConditionedPhase2):
    """Explicit measured-minus-reference PVA, in the fixed measured body frame."""
    def __init__(self,backbone,include_execution_delay=False):
        super().__init__(backbone)
        self.register_buffer('_reference_scale',torch.tensor([1.,1.,1.,4.,4.,4.,6.,6.,6.]),persistent=False)
        self.include_execution_delay=include_execution_delay
        self.reference_encoder=nn.Sequential(nn.Linear(10 if include_execution_delay else 9,64),nn.SiLU(),nn.Linear(64,backbone.d_action))
        nn.init.zeros_(self.reference_encoder[-1].weight);nn.init.zeros_(self.reference_encoder[-1].bias)
    def forward(self,video,state_goal,v_cmd,coeff,t_video,t_action,prev,prev_mask,*,target_history,reference_error_body,execution_delay_s=None):
        if target_history.shape[1:]!=(9,10) or reference_error_body.shape[1:]!=(9,):raise ValueError('Invalid reference context')
        scale=self._reference_scale.to(dtype=reference_error_body.dtype);context=reference_error_body/scale
        if self.include_execution_delay:
            if execution_delay_s is None:raise ValueError('Explicit observation-to-execution delay required')
            delay=execution_delay_s.reshape(-1,1).to(context)
            if delay.shape[0]!=context.shape[0] or not torch.isfinite(delay).all() or (delay<0).any():raise ValueError('Invalid execution delay')
            context=torch.cat([context,delay/.3],dim=1)
        b=self.backbone;v=b._tokenize(video);a=b.state_action_encoder(state_goal,v_cmd,coeff,prev,prev_mask);delta=self.target_encoder(target_history.flatten(1))+self.reference_encoder(context);a=torch.cat([a[:,:1]+delta[:,None],a[:,1:]],1);tv,av=b.video_time_embedder(t_video);ta,aa=b.action_time_embedder(t_action)
        for layer in b.layers:v,a=layer(v,a,av,aa,(b.rope_cos,b.rope_sin),num_video_tokens=b.num_video_tokens)
        return b.video_output_head(v,tv),b.action_decoder(a,ta)
