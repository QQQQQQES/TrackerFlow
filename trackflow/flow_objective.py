"""Explicit joint flow-matching objective for the public FlowPilot scheduler.
Independent video/action times; condition latent is never noised or supervised.
"""
import torch
from torch.nn import functional as F

def prepare_joint_flow(clean_video, clean_coeffs, noise_video, noise_coeffs,
                       t_video, t_action, scheduler):
    if clean_video.ndim!=5 or clean_video.shape[2]!=3:raise ValueError('expected current+2 future latents')
    if noise_video.shape!=clean_video[:,:,1:].shape or noise_coeffs.shape!=clean_coeffs.shape:raise ValueError('noise shape mismatch')
    if clean_coeffs.shape[0]!=clean_video.shape[0]:raise ValueError('batch mismatch')
    def sigma(ids,ndim):
        if ids.ndim!=1 or len(ids)!=clean_video.shape[0] or not torch.equal(ids,ids.long()) or torch.any((ids<0)|(ids>=scheduler.num_train_timesteps)):raise ValueError('invalid discrete time ids')
        return scheduler.sigmas.to(ids.device)[ids.long()].reshape((-1,)+(1,)*(ndim-1))
    sv=sigma(t_video,5);sa=sigma(t_action,3)
    return {'video_input':torch.cat([clean_video[:,:,:1],(1-sv)*clean_video[:,:,1:]+sv*noise_video],2),
            'coeff_input':(1-sa)*clean_coeffs+sa*noise_coeffs,
            'video_target':noise_video-clean_video[:,:,1:],
            'coeff_target':noise_coeffs-clean_coeffs}

def joint_flow_loss(video_prediction,coeff_prediction,batch,video_weight=1.):
    if video_weight<0:raise ValueError('negative video weight')
    if video_prediction.shape!=batch['video_target'].shape or coeff_prediction.shape!=batch['coeff_target'].shape:raise ValueError('prediction/target shape mismatch')
    lv=F.mse_loss(video_prediction.float(),batch['video_target'].float())
    la=F.mse_loss(coeff_prediction.float(),batch['coeff_target'].float())
    return {'total':la+video_weight*lv,'action':la,'video':lv}


def masked_regression(prediction, target, mask, *, smooth=False):
    """Reduce over eligible rows; excluded targets may be absent (NaN)."""
    if prediction.shape != target.shape or prediction.shape[:mask.ndim] != mask.shape:
        raise ValueError('Regression mask and prediction/target shapes differ')
    if mask.dtype != torch.bool:
        raise ValueError('Regression masks must be boolean')
    pred = prediction[mask].float()
    if pred.numel() == 0:
        return pred.sum()  # differentiable zero, including all-masked batches
    target = target[mask].float()
    return F.smooth_l1_loss(pred, target) if smooth else F.mse_loss(pred, target)


def masked_joint_flow_loss(video_prediction,coeff_prediction,batch,imitation_mask,world_mask,video_weight=1., *, visual_position_prediction=None):
    """Per-window masks; rejected actions receive exactly zero direct action supervision."""
    if video_prediction.shape!=batch['video_target'].shape or coeff_prediction.shape!=batch['coeff_target'].shape:
        raise ValueError('prediction/target shape mismatch')
    b=video_prediction.shape[0]
    def mask(x):
        x=torch.as_tensor(x,device=video_prediction.device,dtype=torch.float32)
        if x.shape!=(b,) or not torch.isfinite(x).all() or not torch.all((x==0)|(x==1)):
            raise ValueError('Expected binary [B] loss mask')
        return x
    am,wm=mask(imitation_mask),mask(world_mask)
    if video_weight<0:raise ValueError('Negative video weight')
    la=masked_regression(coeff_prediction,batch['coeff_target'],am.bool())
    lv=masked_regression(video_prediction,batch['video_target'],wm.bool())
    losses={'total':la+video_weight*lv,'action':la,'video':lv}
    if visual_position_prediction is not None:
        position=masked_regression(visual_position_prediction,batch['visual_position'],
                                   batch['visual_position_mask'],smooth=True)
        losses.update(total=losses['total']+position,visual_position=position)
    return losses
