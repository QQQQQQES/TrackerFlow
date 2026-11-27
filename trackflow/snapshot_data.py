"""Measured sensor-state-action contract shared by training and offline inference."""
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .depth_contract import depth_mm_to_inputs
from .reference_frame_contract import reference_condition


def load_snapshot(folder):
    folder=Path(folder)
    with np.load(folder/"clip.npz") as data:
        state=data["actual_state"].copy()
        targets=data["target_reference_truth_world"].copy()
        stamps=data["time_s"].copy()
        world_controls=data["teacher_controls_world"].copy()
    if state.shape!=(17,13) or targets.shape!=(17,3) or stamps.shape!=(17,):
        raise ValueError("Expected 8 past, 1 current and 8 future observations")
    if not np.isfinite(state).all() or np.any(np.diff(stamps)<=0):
        raise ValueError("Invalid sensor state or timestamps")
    current=state[8]
    rotation=Rotation.from_quat(current[9:]).as_matrix()
    origin=current[:3]
    velocity=np.zeros((9,3))
    velocity[1:]=np.diff(targets[:9],axis=0)/np.diff(stamps[:9])[:,None]
    raw=reference_condition(*current[:9].reshape(3,3),current[9:],
                            tuple(current[:9].reshape(3,3)),targets[8],velocity[-1])["state_goal_raw"]
    history=np.c_[(targets[:9]-origin)@rotation/20,
                  velocity@rotation/4,np.ones(9),np.zeros(9),np.ones((9,2))].astype("f")
    controls=((world_controls-origin)@rotation).astype("f")
    fixed=np.stack([raw[:3],raw[:3]+raw[3:6]*1.6/7,
                    raw[:3]+2*raw[3:6]*1.6/7+raw[6:9]*1.6**2/42])
    if not np.allclose(fixed,controls[:3],atol=1e-5):
        raise ValueError("Teacher start PVA and measured state disagree")
    frames=[]
    for k in range(8,17):
        image=cv2.imread(str(folder/f"{k:02}_depth.png"),cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(folder/f"{k:02}_depth.png")
        frames.append(depth_mm_to_inputs(image)[0])
    if abs(stamps[8]-stamps[0]-.4)>1e-6 or abs(stamps[-1]-stamps[8]-1.6)>1e-6:
        raise ValueError("History span or future span differs from this snapshot contract")
    return dict(raw=raw,history=history,controls=controls,depth_video=np.stack(frames),
                origin=origin,rotation=rotation,time_s=stamps)
