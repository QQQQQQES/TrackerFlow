"""Frame-aligned observation clips. Action eligibility is per clip, never per frame."""
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from trackflow.depth_contract import depth_mm_to_inputs


class ObservationReplayDataset(Dataset):
    def __init__(self, clips):
        self.clips = list(clips)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        frames_dir, review_dir = map(Path, self.clips[index])
        def read(path):
            return json.loads(path.read_text())

        frames = read(frames_dir / 'frames.json')
        estimates = read(review_dir / 'replay.json')
        policy = read(review_dir / 'label_review.json')
        rules = policy['frames']
        if policy['archive_imitation_candidate'] is not False:
            raise ValueError('Observation-only loader requires a rejected imitation window')
        if not frames or len(frames) != len(estimates) or len(frames) != len(rules):
            raise ValueError('Frame, filter and supervision counts differ')
        depth, valid, boxes, visual = [], [], [], []
        previous = -float('inf')
        for i, (frame, ekf, rule) in enumerate(zip(frames, estimates, rules)):
            t = frame['t']
            if not (previous < t and t == ekf['t'] == rule['t']):
                raise ValueError('Unaligned observation time')
            previous = t
            if rule['action_imitation_for_cold_start_replay']:
                raise ValueError('A rejected clip contains a positive imitation mask')
            raw = cv2.imread(str(frames_dir / f'{i:03}_depth.png'), cv2.IMREAD_UNCHANGED)
            if raw is None:
                raise FileNotFoundError(f'Missing depth frame {i}')
            normalized, metres = depth_mm_to_inputs(raw)
            depth.append(normalized)
            valid.append(np.isfinite(metres))
            use = bool(rule['visual_position_supervision'])
            if use != frame['visible'] or use != (frame['box'] is not None):
                raise ValueError(f'Invalid visibility label at {t}')
            if use:
                x,y,w,h = frame['box']
                height,width = raw.shape
                boxes.append([(x+w/2)/width, (y+h/2)/height])
            else:
                boxes.append([np.nan, np.nan])
            visual.append(use)
        def field(name, dtype):
            return torch.tensor([r[name] for r in estimates], dtype=dtype)
        return dict(time_s=field('t', torch.float64),
                    depth=torch.from_numpy(np.stack(depth)),
                    depth_valid=torch.from_numpy(np.stack(valid)),
                    ekf_position_world=field('pos', torch.float32),
                    ekf_velocity_world=field('vel', torch.float32),
                    ekf_variance=field('sigma_diag', torch.float32),
                    measurement=field('measurement_update', torch.bool),
                    confirmed=field('confirmed', torch.bool),
                    measurement_age_s=field('age', torch.float32),
                    visual_position=torch.tensor(boxes,dtype=torch.float32),
                    visual_position_mask=torch.tensor(visual),
                    imitation_loss_mask=torch.tensor(False))
