"""Publish an accepted teacher-prefix dataset and verify the stored time mapping."""
import json
from pathlib import Path
import sys

import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def pack(folder, delay_ms):
    read=lambda name:json.loads((folder/name).read_text())
    if not read('result.json')['accepted']:
        raise ValueError('episode not admitted')
    fs=read('frames.json')
    with np.load(folder/'trace.npz') as raw:
        states=raw['states']
        owner=raw['owner']
        cmd=raw['issued_so3']
        stamps=raw['time']
        sources=raw['source_tick']
        modes=raw['target_mode']
        segments=raw['target_segment_id'] if 'target_segment_id' in raw else raw['target_mode']
        feet=raw['feet']
        target_velocity=raw['target_velocity']
    torso=feet+np.array([0.,0.,1.15],dtype=feet.dtype)
    ticks=np.array([f['tick'] for f in fs])
    lookup={int(k):i for i,k in enumerate(ticks)}
    pixels_by_tick={int(f['tick']):float(f.get('teacher_person_pixels',0)) for f in fs}
    anchors=[]
    inputs=[]
    targets=[]
    realized=[]
    target_future_xyz=[]
    target_future_vis=[]
    target_anchor_xv=[]
    anchor_ego_va=[]
    transitions=np.flatnonzero(segments[1:]!=segments[:-1])+1
    switch_metadata=[]
    rejected={'incomplete_horizon':0,'non_expert_control':0}
    offsets=np.arange(8,97,8,dtype=np.int64)
    forward=Rotation.from_quat(states[:,9:13]).as_matrix()[:,:,0]
    yaw_measured=np.unwrap(np.arctan2(forward[:,1],forward[:,0]))
    for a in read('prefix_index.json'):
        k=a['tick']
        end=a['end_tick_exclusive']
        # Capture is 40 ms. At 50 ms latency the latest available exposure is 80 ms old.
        deadline=stamps[k]-delay_ms/1000
        j=np.searchsorted(stamps[ticks],deadline+1e-10,side='right')-1
        if j<0:
            continue
        history=[lookup.get(h) for h in range(int(ticks[j])-40,int(ticks[j])+1,8)]
        if None in history or end-k!=12:
            continue
        if not np.all(owner[k:end]=='expert') or not np.all(sources[k:end]==k):
            raise ValueError('expert label ownership mismatch')
        stop=k+int(offsets[-1])
        if stop>=len(states):
            rejected['incomplete_horizon']+=1
            continue
        if not np.all(owner[k:stop]=='expert'):
            rejected['non_expert_control']+=1
            continue
        # Future script metadata belongs to the audit group, never the visual input.
        last=transitions[transitions<=k]
        upcoming=transitions[(transitions>k)&(transitions<=stop)]
        switch_metadata.append((int(upcoming[0]-k) if len(upcoming) else -1,
                                int(k-last[-1]) if len(last) else -1,
                                str(modes[k]),str(modes[upcoming[0]]) if len(upcoming) else ''))
        rot=Rotation.from_quat(states[k,9:13])
        forward=rot.apply([1.,0.,0.])
        heading0=np.arctan2(forward[1],forward[0])
        yaw=np.unwrap(np.r_[heading0,cmd[k:end,9]])[1:]-heading0
        realized.append(np.c_[rot.inv().apply(states[k+offsets,:3]-states[k,:3]),
                              yaw_measured[k+offsets]-yaw_measured[k]])
        targets.append(np.c_[rot.inv().apply(cmd[k:end,:3]-states[k,:3]),yaw])
        target_future_xyz.append(rot.inv().apply(torso[k+offsets]-states[k,:3]))
        target_future_vis.append([pixels_by_tick.get(int(k+off),np.nan) for off in offsets])
        target_anchor_xv.append(np.r_[rot.inv().apply(torso[k]-states[k,:3]),
                                      rot.inv().apply(target_velocity[k]-states[k,3:6])])
        anchor_ego_va.append(np.r_[rot.inv().apply(states[k,3:6]),
                                   rot.inv().apply(states[k,6:9])])
        inputs.append(history)
        anchors.append(k)
    tmp=folder/'episode.h5.tmp'
    with h5py.File(tmp,'w') as h:
        h.attrs.update(version=3,visual_delay_ms=delay_ms,depth_unit='axial_mm',mask_source='native bare/empty depth difference, audit only',
                       label_schema='realized_12x80ms',label='measured teacher position and yaw at positive future offsets; anchor FLU and radians',
                       dt_s=.01,episode=read('result.json')['episode'])
        obs=h.create_group('observations')
        audit=h.create_group('audit')
        train=h.create_group('training')
        priv=h.create_group('privileged')
        priv.attrs.update(
            frame='anchor_flu',
            torso_offset_z_m=1.15,
            target_anchor_vel_definition='relative_velocity: R_anchor^T (v_target - v_ego)',
            visible_pixel_threshold=30,
        )
        anchor_array=np.array(anchors,dtype=np.int64)
        obs['tick']=ticks
        obs['exposure_s']=stamps[ticks]
        obs['available_s']=stamps[ticks]+delay_ms/1000
        obs['is_keyframe']=np.isin(ticks,anchor_array)
        obs['velocity_flu']=np.array([f['velocity_flu'] for f in fs],np.float32)
        obs['omega_flu']=np.array([f['omega_flu'] for f in fs],np.float32)
        obs['omega_valid']=[f['omega_valid'] for f in fs]
        obs['gravity_flu']=np.array([f['gravity_flu'] for f in fs],np.float32)
        obs['prompt_valid']=[f['person_box_xywh'] is not None for f in fs]
        obs['person_box_xywh']=np.array([f['person_box_xywh'] if f['person_box_xywh'] is not None else [-1]*4 for f in fs])
        obs['svm_margin']=np.array([np.nan if f['svm_margin'] is None else f['svm_margin'] for f in fs],np.float32)
        audit['is_perturbing']=np.r_[owner=='perturbation',False][ticks]
        for source,group,name,dtype in [('rgb',obs,'rgb',np.uint8),('depth',obs,'depth',np.uint16),
                                         ('teacher_mask',audit,'person_mask',np.uint8)]:
            for i,f in enumerate(fs):
                with Image.open(folder/'rgbd'/f[source]) as im:
                    array=np.array(im,dtype=dtype)
                if not i:
                    dataset=group.create_dataset(name,(len(fs),*array.shape),dtype=dtype,
                                                 chunks=(1,*array.shape),compression='lzf')
                dataset[i]=array
        train['anchor_tick']=anchor_array
        train['d_ref_m']=np.full(len(anchors),3.,np.float32)
        train['decision_s']=stamps[anchor_array]
        train['history_frame_index']=np.array(inputs,dtype=np.int64).reshape(-1,6)
        train['realized_xyz_yaw_flu']=np.asarray(realized,np.float32).reshape(-1,12,4)
        train['future_time_s']=offsets*.01
        audit['first_future_switch_offset_ticks']=np.array([x[0] for x in switch_metadata],np.int64)
        audit['ticks_since_latest_switch']=np.array([x[1] for x in switch_metadata],np.int64)
        last_image_ticks=ticks[np.asarray(inputs,dtype=np.int64).reshape(-1,6)[:,-1]]
        age=np.asarray([x[1] for x in switch_metadata],dtype=np.int64)
        audit['latest_switch_after_last_image']=(age>=0)&(anchor_array-age>last_image_ticks)
        audit['mode_at_anchor']=np.asarray([x[2] for x in switch_metadata],dtype='S16')
        audit['mode_after_next_switch']=np.asarray([x[3] for x in switch_metadata],dtype='S16')
        for reason,count in rejected.items():
            audit.attrs['skipped_'+reason]=count
        train['issued_xyz_yaw_flu']=np.array(targets,dtype=np.float32).reshape(-1,12,4)
        train['anchor_ego_vel_acc_flu']=np.asarray(anchor_ego_va,dtype=np.float32).reshape(-1,6)
        priv['target_future_xyz_flu']=np.asarray(target_future_xyz,dtype=np.float32).reshape(-1,12,3)
        vis_arr=np.asarray(target_future_vis,dtype=np.float32).reshape(-1,12)
        priv['target_future_visible']=vis_arr
        priv['target_future_visible_mask']=(np.nan_to_num(vis_arr,nan=0.)>=30.).astype(np.uint8)
        priv['target_anchor_xyz_vel_flu']=np.asarray(target_anchor_xv,dtype=np.float32).reshape(-1,6)
    with h5py.File(tmp,'r') as h:
        history=h['training/history_frame_index'][:]
        assert np.all(np.diff(ticks[history],axis=1)==8)
        assert np.all(h['observations/available_s'][:][history[:,-1]] <= stamps[anchor_array]+1e-9)
        assert int(h['observations/is_keyframe'][:].sum())==len(anchors)
        assert not np.any(h['observations/is_keyframe'][:] & h['audit/is_perturbing'][:])
        assert h['observations/rgb'].shape[:3]==h['observations/depth'].shape==h['audit/person_mask'].shape
        assert h['privileged/target_future_xyz_flu'].shape==(len(anchors),12,3)
        assert h['privileged/target_future_visible'].shape==(len(anchors),12)
        assert h['privileged/target_anchor_xyz_vel_flu'].shape==(len(anchors),6)
        assert h['training/anchor_ego_vel_acc_flu'].shape==(len(anchors),6)
    tmp.replace(folder/'episode.h5')
    print('HDF5 verified',folder.name,len(anchors),'anchors',flush=True)


if __name__=='__main__':
    pack(Path(sys.argv[1]),int(sys.argv[2]))
