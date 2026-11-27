"""Shared live/offline depth units, resize and normalization contract."""
import cv2
import numpy as np

def depth_mm_to_inputs(raw_mm):
    raw=np.asarray(raw_mm)
    if raw.ndim!=2 or raw.dtype.kind!='u' or raw.dtype.itemsize!=2:
        raise ValueError('Expected a two-dimensional uint16 millimetre depth image')
    metres=raw.astype(np.float32)/1000.
    screen=cv2.resize(metres,(160,96),interpolation=cv2.INTER_NEAREST)
    screen[screen<=0]=np.nan
    normalized=np.nan_to_num(screen,nan=0.).clip(0,20)/20
    return normalized.astype(np.float32),screen
