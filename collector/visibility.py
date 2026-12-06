"""V3-only fallback after all strictly visible candidates failed."""
import numpy as np


def visibility_rank(in_view, visible, dt, elapsed_loss):
    """Check every loss overlapping the committed 0.48 s and require predicted reacquisition."""
    commit=round(.48/dt)+1
    if not in_view[:commit].all():
        return None
    if visible[:commit].all():
        return (0,0.,0.)
    lost=~visible
    edges=np.diff(np.r_[False,lost,False].astype(int))
    runs=[(a,b) for a,b in zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)) if a<commit]
    for a,b in runs:
        duration=(b-a)*dt+(elapsed_loss if a==0 else 0.)
        if b==len(visible) or duration>1.5 or not in_view[a:b].all():
            return None
    return (1,sum(b-a for a,b in runs)*dt,runs[0][1]*dt)


class VisibilityFallback:
    def __init__(self, teacher, elapsed_loss, label_fn=None):
        self.label_fn=label_fn or teacher.bernstein_label
        self.teacher=teacher
        self.elapsed_loss=elapsed_loss
        self.candidates=[]
        self.rejections={}
        self.fit_only=[]

    def observe(self,name,curves,target,vel,heading,measurements,scores,fit):
        reasons=set()
        gap_ranges={}
        if fit>.12:reasons.add('position_fit')
        for stage,path,q in zip(('nodes','fitted'),curves,scores):
            gap=np.linalg.norm(path[0,:,:2]-target[:,:2],axis=1)
            gap_min, gap_max = float(gap.min()), float(gap.max())
            gap_ranges[stage] = dict(min_m=gap_min, max_m=gap_max)
            for label,bad in [('gap',gap_min<1.2 or gap_max>7.5),
                              ('clearance',q['body_clearance_min_m']<.45),
                              ('speed',q['speed_max_mps']>5.15),('acceleration',q['accel_max_mps2']>7.),
                              ('yaw',q['yaw_rate_max_radps']>1.57)]:
                if bad:reasons.add(stage+'_'+label)
        self.rejections[name]=dict(reasons=sorted(reasons),nodes_accel=scores[0]['accel_max_mps2'],
                                   fitted_accel=scores[1]['accel_max_mps2'], gap_ranges=gap_ranges)
        if reasons:
            if reasons=={'fitted_acceleration'}:
                self.fit_only.append((name,curves,target,heading))
            return
        self.candidates.append((name,curves,target,heading,scores))

    def terminal_audit(self):
        # Diagnostic only: ask whether removing just the fitted acceleration rejection
        # would leave an otherwise admissible trajectory. Never execute that trajectory.
        for name,curves,target,heading in self.fit_only:
            self.rejections[name]['would_pass_except_fit_accel']=all(
                self.path_rank(path,target,heading) is not None for path in curves)
        for name,curves,target,heading,_ in self.candidates:
            reasons={self.path_rank(path,target,heading,True) for path in curves}
            self.rejections[name]['visibility_rejections']=sorted(r for r in reasons if r)
        return self.rejections

    def path_rank(self,path,target,heading,explain=False):
        from camera_pose_contract import camera_states
        teacher=self.teacher
        t=teacher.engine.T
        rot,cam,_,_=camera_states(path[0],path[2],target,t,heading)
        view=rot@teacher.sim.camera_mount
        # Interior points covering lower torso, chest and head. Keep a 3-pixel border.
        points=target[:,None,:]+np.array([[0.,0.,-.25],[0.,0.,.20],[0.,0.,.48]])[None]
        local=np.einsum('nji,nkj->nki',view,points-cam[:,None,:])
        tan_v=np.tan(np.pi/6)
        px=tan_v/(270/2)
        forward=local[:,:,0]
        in_view=(forward>.5)&(abs(local[:,:,1])<forward*(tan_v*16/9-3*px))&(abs(local[:,:,2])<forward*(tan_v-3*px))
        cameras=np.broadcast_to(cam[:,None,:],points.shape)
        los=teacher.sim.query_visibility(cameras.reshape(-1,3),points.reshape(-1,3)).reshape(in_view.shape)>=.1
        inside=in_view.any(axis=1)
        visible=(in_view&los).any(axis=1)
        rank=visibility_rank(inside,visible,teacher.DT,self.elapsed_loss)
        if not explain:
            return rank
        if rank is not None:
            return None
        off=np.flatnonzero(~inside[:round(.48/teacher.DT)+1])
        if not len(off):
            return 'occlusion_or_reacquisition'
        j=off[0]
        if (forward[j]>.5).all() and (local[j,:,2]<=-forward[j]*(tan_v-3*px)).all():
            return 'bottom_fov'
        return 'other_fov' 

    def pick(self):
        best=None
        for name,curves,target,heading,scores in self.candidates:
            ranks=[self.path_rank(path,target,heading) for path in curves]
            if any(r is None for r in ranks):
                continue
            tier,duration,reacquire=max(ranks)
            rank=(tier,duration,reacquire,scores[1]['cost'],name)
            if best is None or rank<best[0]:
                best=(rank,name,curves[0],dict(scores[1],accepted=True,strict_accepted=False,visibility_tier=('occlusion_recovery' if tier else 'body_visible'),
                                               predicted_loss_duration_s=duration,predicted_reacquisition_s=reacquire))
        if best is None:
            return None
        _,name,path,quality=best
        ctrl,curve,_=self.label_fn(path)
        return ctrl,curve,name,quality
