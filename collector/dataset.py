"""PyTorch reader for finalized v3 HDF5 episodes with causal, fixed-spacing histories."""
import argparse
from bisect import bisect_right
from collections import OrderedDict
import os
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset

# Exact left<->right (+y <-> -y) mirror permutation for the 14 SFC corridor normals:
# 0:+x, 1:-x, 2:+y, 3:-y, 4:+z, 5:-z, 6:+x+y, 7:+x-y, 8:-x+y, 9:-x-y, 10:+y+z, 11:-y+z, 12:+y-z, 13:-y-z
SFC_HFLIP_PERM = np.array([0, 1, 3, 2, 4, 5, 7, 6, 9, 8, 11, 10, 13, 12], dtype=np.int64)


class TrackingHDF5Dataset(Dataset):
    def __init__(self, data_dir, history_len=6, max_depth=15., augment=True, action='auto', delay_jitter=False, include_privileged=False, depth_only=False):
        if not 1 <= history_len <= 6 or not np.isfinite(max_depth) or max_depth <= 0:
            raise ValueError('Expected 1–6 history frames and positive finite max_depth (metres)')
        root=Path(data_dir)
        files=[root] if root.is_file() else sorted(root.rglob('episode.h5'))
        self.file_paths=[p for p in files if p.name=='episode.h5' and
                         all(not s.endswith('.partial') for s in p.parts)]
        if not self.file_paths:
            raise FileNotFoundError(f'No published v3 episode.h5 in {root}')
        if action not in ('auto','realized','prefix'):
            raise ValueError('action must be auto, realized or prefix')
        self.action=action
        self.delay_jitter=bool(delay_jitter)
        self.include_privileged=bool(include_privileged)
        self.depth_only=bool(depth_only)
        self.history_len=history_len
        self.max_depth=float(max_depth)
        self.augment=augment
        self._ends=[]
        self._handles=OrderedDict()
        self._pm_small_cache={}
        self._sfc_cache={}
        self._pid=os.getpid()
        size=0
        for path in self.file_paths:
            with h5py.File(path,'r') as h:
                if h.attrs['version']!=3:
                    raise ValueError(f'Unsupported schema in {path}')
                obs,train=h['observations'],h['training']
                ticks=obs['tick'][:]
                anchors=train['anchor_tick'][:]
                history=train['history_frame_index'][:]
                if not np.array_equal(ticks[obs['is_keyframe'][:]],anchors):
                    raise ValueError(f'Keyframe and action index disagree in {path}')
                if (history.shape!=(len(anchors),6) or np.any(history<0) or np.any(history>=len(ticks))
                        or np.any(np.diff(ticks[history],axis=1)!=8)):
                    raise ValueError(f'Invalid 80 ms histories in {path}')
                if (np.any(obs['available_s'][:][history[:,-1]]>train['decision_s'][:]+1e-9)
                        or np.any(h['audit/is_perturbing'][:][obs['is_keyframe'][:]])):
                    raise ValueError(f'Non-causal history or perturbation label in {path}')
                if train['issued_xyz_yaw_flu'].shape != (len(anchors),12,4):
                    raise ValueError(f'Invalid expert prefix in {path}')
                field='realized' if 'realized_xyz_yaw_flu' in train else 'prefix'
                if action=='auto':
                    if self.action not in ('auto',field):
                        raise ValueError('Mixed trajectory horizons; use separate datasets or request action=prefix')
                    self.action=field
                if self.action=='realized':
                    if field!='realized' or train['realized_xyz_yaw_flu'].shape!=(len(anchors),12,4):
                        raise ValueError(f'Missing 0.96 s label in {path}; repack original accepted traces')
                    np.testing.assert_allclose(train['future_time_s'][:],np.arange(1,13)*.08)
                if self.include_privileged:
                    if 'privileged' not in h:
                        raise ValueError(f'Missing privileged group in {path}; repack with updated pack_episode.py')
                    priv=h['privileged']
                    if (priv['target_future_xyz_flu'].shape!=(len(anchors),12,3)
                            or priv['target_future_visible'].shape!=(len(anchors),12)
                            or priv['target_future_visible_mask'].shape!=(len(anchors),12)
                            or priv['target_anchor_xyz_vel_flu'].shape!=(len(anchors),6)):
                        raise ValueError(f'Invalid privileged target shapes in {path}')
                size+=len(anchors)
                self._ends.append(size)

    def __len__(self):
        return self._ends[-1]

    def __getstate__(self):
        return {**self.__dict__,'_handles':OrderedDict(),'_pm_small_cache':{},'_sfc_cache':{},'_pid':None}

    def close(self):
        for handle in self._handles.values():
            handle.close()
        self._handles.clear()

    def _file(self,idx):
        if self._pid != os.getpid():
            self.close()
            self._pid=os.getpid()
        if idx not in self._handles:
            if len(self._handles)>=8:
                self._handles.popitem(last=False)[1].close()
            self._handles[idx]=h5py.File(self.file_paths[idx],'r')
        self._handles.move_to_end(idx)
        return self._handles[idx]

    def _depth(self,raw,rng):
        depth=raw.astype(np.float32)*.001
        if rng is not None:
            for frame in depth:
                valid=frame>0
                clean=frame.copy()
                # These are selectable synthetic degradations, not a calibrated sensor fit.
                noise=(.004*np.minimum(frame,self.max_depth)**2+.01)*rng.standard_normal(frame.shape)
                frame[valid]=np.maximum(0.,frame[valid]+noise[valid])
                h,w=frame.shape
                for _ in range(rng.integers(2,8)):
                    dh=rng.integers(1,max(2,h//10+1))
                    dw=rng.integers(1,max(2,w//10+1))
                    y=rng.integers(h-dh+1)
                    x=rng.integers(w-dw+1)
                    frame[y:y+dh,x:x+dw]=0.
                grad=abs(cv2.Sobel(clean,cv2.CV_32F,1,0))+abs(cv2.Sobel(clean,cv2.CV_32F,0,1))
                frame[(grad>1.5)&(rng.random(frame.shape)<.35)]=0.
                # Gemini 336L outdoor stereo flying-pixel noise (sparse foreground spikes)
                if rng.random() < 0.5:
                    n_spikes = int(rng.integers(15, 60))
                    sy = rng.integers(0, h, size=n_spikes)
                    sx = rng.integers(0, w, size=n_spikes)
                    frame[sy, sx] = rng.uniform(0.4, 2.8, size=n_spikes).astype(np.float32)
        return np.clip(depth,0.,self.max_depth)/self.max_depth

    def _prompt_and_occlusion(self, boxes, valid, svm_margin, depth_norm, rng):
        k, height, width = depth_norm.shape
        present = valid.copy()
        depth_out = depth_norm.copy()
        occluded_idx = np.zeros(k, dtype=bool)
        if rng is not None:
            # 20% contiguous trailing occlusion (2..5 frames) with consistent foreground depth occluder
            if k >= 2 and rng.random() < 0.20:
                drop_len = int(rng.integers(2, min(6, k + 1)))
                start = k - drop_len
                present[start:] = False
                occluded_idx[start:] = True
            # 10% random short single/double-frame detector drop (prompt only)
            elif rng.random() < 0.10:
                begin = int(rng.integers(k))
                present[begin:begin + int(rng.integers(1, 3))] = False

        mask = np.zeros((k, height, width), np.float32)
        box_feat = np.zeros((k, 6), np.float32)  # [cx, cy, w, h, d_box_norm, svm_margin_norm]

        # Sample one consistent foreground tree-trunk depth for contiguous occlusion across frames
        occluder_depth_norm = None
        if occluded_idx.any():
            occluder_depth_norm = float(rng.uniform(0.08, 0.22))  # ~1.2 - 3.3 m foreground trunk

        for i, (x, y, w, h) in enumerate(boxes):
            if occluded_idx[i] and valid[i]:
                # Paste a vertical foreground occluder strip over the person so depth CNN cannot cheat
                pad_x = int(max(4, round(0.25 * max(w, 1))))
                x0, x1 = int(np.clip(x - pad_x, 0, width)), int(np.clip(x + w + pad_x, 0, width))
                if x1 > x0:
                    roi = depth_out[i, max(0, int(y)):min(height, int(y + h)), x0:x1]
                    pos = roi[roi > 0]
                    d_fg = occluder_depth_norm
                    if pos.size > 0:
                        d_fg = min(d_fg, max(0.05, float(np.median(pos)) - 0.03))
                    depth_out[i, :, x0:x1] = np.minimum(
                        np.where(depth_out[i, :, x0:x1] > 0, depth_out[i, :, x0:x1], d_fg),
                        d_fg,
                    )
                continue

            if not present[i]:
                continue
            if rng is not None:
                dx = rng.uniform(-0.05, 0.05) * max(w, 20.0)
                dy = rng.uniform(-0.05, 0.05) * max(h, 20.0)
                scale_w = rng.uniform(0.90, 1.10)
                scale_h = rng.uniform(0.90, 1.10)
                cx0, cy0 = x + 0.5 * w + dx, y + 0.5 * h + dy
                w, h = w * scale_w, h * scale_h
                x, y = cx0 - 0.5 * w, cy0 - 0.5 * h
            x0, x1 = int(np.clip(round(x), 0, width)), int(np.clip(round(x + w), 0, width))
            y0, y1 = int(np.clip(round(y), 0, height)), int(np.clip(round(y + h), 0, height))
            if x1 > x0 and y1 > y0:
                mask[i, y0:y1, x0:x1] = 1.0
                roi = depth_out[i, y0:y1, x0:x1]
                pos = roi[roi > 0]
                d_box = float(np.median(pos)) if pos.size > 0 else 0.0
                margin = float(svm_margin[i]) if np.isfinite(svm_margin[i]) else 0.0
                box_feat[i] = [
                    (0.5 * (x0 + x1)) / width,
                    (0.5 * (y0 + y1)) / height,
                    (x1 - x0) / width,
                    (y1 - y0) / height,
                    d_box,
                    np.clip(margin, -2.0, 4.0) / 4.0,
                ]
            else:
                present[i] = False
        return mask, present, box_feat, depth_out, occluded_idx

    def __getitem__(self,idx):
        if idx<0:
            idx+=len(self)
        if not 0 <= idx < len(self):
            raise IndexError(idx)
        episode=bisect_right(self._ends,idx)
        row=idx-(self._ends[episode-1] if episode else 0)
        h=self._file(episode)
        obs,train=h['observations'],h['training']
        frames=train['history_frame_index'][row,-self.history_len:]
        extra_delay_s = 0.0
        if self.delay_jitter and self.augment:
            # Training-only simulated delay. Keep the action anchor and its body frame fixed.
            delay_ticks=4 if torch.randint(2,()).item()==0 else 8
            anchor=int(train['anchor_tick'][row])
            desired=anchor-delay_ticks-np.arange(self.history_len-1,-1,-1)*8
            ticks=obs['tick'][:]
            rows=np.searchsorted(ticks,desired)
            if np.all(rows<len(ticks)) and np.array_equal(ticks[rows],desired):
                frames=rows
                extra_delay_s = delay_ticks * 0.01
        # Regular stride uses a native HDF5 hyperslab instead of a per-pixel point selection.
        stride=int(frames[1]-frames[0]) if len(frames)>1 else 1
        if np.all(np.diff(frames)==stride):
            frames=slice(int(frames[0]),int(frames[-1])+1,stride)
        rng=np.random.default_rng(int(torch.randint(2**31-1,()).item())) if self.augment else None
        depth=self._depth(obs['depth'][frames],rng)
        svm_margin = obs['svm_margin'][frames] if 'svm_margin' in obs else np.zeros(len(depth), np.float32)
        boxes_raw = obs['person_box_xywh'][frames]
        prompt,present,box_feat,depth,occluded_idx=self._prompt_and_occlusion(
            boxes_raw,obs['prompt_valid'][frames],svm_margin,depth,rng
        )
        velocity=obs['velocity_flu'][frames]
        ego=np.concatenate((velocity,obs['omega_flu'][frames],obs['gravity_flu'][frames]),axis=1)
        available_s = obs['available_s'][frames].astype(np.float64)
        sample=dict(
            depth_obs=torch.from_numpy(depth[:, None]),
            prompt_mask=torch.from_numpy(prompt[:, None]),
            person_box_feat=torch.from_numpy(box_feat),
            ego_vel=torch.from_numpy(velocity),
            ego_state=torch.from_numpy(ego),
            omega_valid=torch.from_numpy(obs['omega_valid'][frames]),
            prompt_valid=torch.from_numpy(present),
            d_ref=torch.tensor([train['d_ref_m'][row]]),
            expert_traj=torch.from_numpy(train['realized_xyz_yaw_flu' if self.action=='realized' else 'issued_xyz_yaw_flu'][row]),
            action_time_s=torch.arange(1,13)*.08 if self.action=='realized' else torch.arange(12)*.01,
            exposure_s=torch.from_numpy(obs['exposure_s'][frames]),
            available_s=torch.from_numpy(available_s),
            decision_s=torch.tensor(train['decision_s'][row],dtype=torch.float64),
        )
        if not self.depth_only:
            rgb_u8 = obs['rgb'][frames]
            rgb = rgb_u8.transpose(0, 3, 1, 2).astype(np.float32) / np.float32(255.0)
            if rng is not None:
                # Mild brightness/contrast jitter for RGB sim-to-real robustness
                gain = float(rng.uniform(0.85, 1.15))
                bias = float(rng.uniform(-0.05, 0.05))
                rgb = np.clip(rgb * gain + bias, 0.0, 1.0)
                # Also occlude RGB where synthetic tree-trunk occlusion was pasted on depth
                _, _, hh, ww = rgb.shape
                for i in range(len(rgb)):
                    if occluded_idx[i]:
                        bx, by, bw, bh = boxes_raw[i]
                        if bw > 0:
                            pad_x = int(max(4, round(0.25 * max(bw, 1))))
                            x0, x1 = int(np.clip(bx - pad_x, 0, ww)), int(np.clip(bx + bw + pad_x, 0, ww))
                            if x1 > x0:
                                trunk_col = np.array([0.18, 0.14, 0.10], dtype=np.float32).reshape(3, 1, 1)
                                rgb[i, :, :, x0:x1] = np.clip(
                                    trunk_col + rng.normal(0.0, 0.03, size=(3, hh, x1 - x0)).astype(np.float32),
                                    0.0, 1.0,
                                )
            sample['rgb_obs'] = torch.from_numpy(rgb)
        if 'anchor_ego_vel_acc_flu' in train:
            sample['anchor_ego_vel_acc_flu']=torch.from_numpy(train['anchor_ego_vel_acc_flu'][row])
        if self.include_privileged:
            priv=h['privileged']
            sample['target_future_xyz_flu']=torch.from_numpy(priv['target_future_xyz_flu'][row])
            sample['target_future_visible']=torch.from_numpy(priv['target_future_visible'][row])
            sample['target_future_visible_mask']=torch.from_numpy(priv['target_future_visible_mask'][row])
            sample['target_anchor_xyz_vel_flu']=torch.from_numpy(priv['target_anchor_xyz_vel_flu'][row])
            if 'person_mask' in h['audit']:
                if episode not in self._pm_small_cache:
                    # Downsample full episode mask once to (T, 9, 15) uint8 (~60 KB/episode) via block max
                    raw_pm = h['audit/person_mask'][:] > 0
                    t_all, hh, ww = raw_pm.shape
                    self._pm_small_cache[episode] = raw_pm.reshape(t_all, 9, hh // 9, 15, ww // 15).any(axis=(2, 4)).astype(np.uint8)
                pm_gt = self._pm_small_cache[episode][frames].astype(np.float32)
                if occluded_idx.any():
                    pm_gt[occluded_idx] = 0.0
                sample['person_mask_gt'] = torch.from_numpy(pm_gt)
            if 'latest_switch_after_last_image' in h['audit']:
                sample['latest_switch_after_last_image']=torch.tensor(bool(h['audit/latest_switch_after_last_image'][row]))
            if episode not in self._sfc_cache:
                sfc_path = self.file_paths[episode].with_name('sfc_corridors.npz')
                if sfc_path.exists():
                    with np.load(sfc_path) as sf:
                        self._sfc_cache[episode] = (sf['b_flu'].astype(np.float32), sf['valid'].astype(bool))
                else:
                    self._sfc_cache[episode] = None
            sfc_entry = self._sfc_cache[episode]
            if sfc_entry is not None:
                sample['sfc_b_flu'] = torch.from_numpy(sfc_entry[0][row])
                sample['sfc_valid'] = torch.tensor(bool(sfc_entry[1][row]))

        # Physically exact left<->right horizontal mirror augmentation (doubles effective trajectories!)
        if rng is not None and rng.random() < 0.5:
            sample['depth_obs'] = torch.flip(sample['depth_obs'], dims=[-1]).contiguous()
            sample['prompt_mask'] = torch.flip(sample['prompt_mask'], dims=[-1]).contiguous()
            if 'rgb_obs' in sample:
                sample['rgb_obs'] = torch.flip(sample['rgb_obs'], dims=[-1]).contiguous()
            if 'person_mask_gt' in sample:
                sample['person_mask_gt'] = torch.flip(sample['person_mask_gt'], dims=[-1]).contiguous()
            bf = sample['person_box_feat'].clone()
            pv_m = sample['prompt_valid'].bool()
            bf[pv_m, 0] = 1.0 - bf[pv_m, 0]
            sample['person_box_feat'] = bf

            ev = sample['ego_vel'].clone()
            ev[:, 1] = -ev[:, 1]
            sample['ego_vel'] = ev

            es = sample['ego_state'].clone()
            # [vx, vy, vz, wx, wy, wz, gx, gy, gz] -> flip vy, wx, wz, gy
            es[:, [1, 3, 5, 7]] = -es[:, [1, 3, 5, 7]]
            sample['ego_state'] = es

            et = sample['expert_traj'].clone()
            # [x, y, z, yaw] -> flip y, yaw
            et[:, [1, 3]] = -et[:, [1, 3]]
            sample['expert_traj'] = et

            if 'anchor_ego_vel_acc_flu' in sample:
                ava = sample['anchor_ego_vel_acc_flu'].clone()
                ava[[1, 4]] = -ava[[1, 4]]
                sample['anchor_ego_vel_acc_flu'] = ava
            if 'target_future_xyz_flu' in sample:
                tf = sample['target_future_xyz_flu'].clone()
                tf[:, 1] = -tf[:, 1]
                sample['target_future_xyz_flu'] = tf
            if 'target_anchor_xyz_vel_flu' in sample:
                ta = sample['target_anchor_xyz_vel_flu'].clone()
                ta[[1, 4]] = -ta[[1, 4]]
                sample['target_anchor_xyz_vel_flu'] = ta
            if 'sfc_b_flu' in sample:
                sample['sfc_b_flu'] = sample['sfc_b_flu'][:, SFC_HFLIP_PERM].clone()
        return sample


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('data_dir')
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--augment',action='store_true')
    parser.add_argument('--privileged',action='store_true')
    args=parser.parse_args()
    dataset=TrackingHDF5Dataset(args.data_dir,augment=args.augment,include_privileged=args.privileged)
    if not len(dataset):
        raise SystemExit('Published episodes contain no trainable anchors')
    preview=Subset(dataset,range(min(2,len(dataset))))
    loader=DataLoader(preview,batch_size=2,num_workers=args.workers,persistent_workers=args.workers>0)
    for batch in loader:
        print('samples',len(dataset),'batch',{k:tuple(v.shape) for k,v in batch.items()})
