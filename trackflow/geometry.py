"""Bernstein evaluation and point-map queries shared by collection and replay."""
from math import comb, factorial
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

RADIUS = .25
POINT_COVER = np.sqrt(3) * .1


def basis(degree, time):
    time = np.asarray(time)
    return np.stack([comb(degree, k) * time**k * (1-time)**(degree-k)
                     for k in range(degree+1)], axis=-1)


def evaluate(controls, duration, time):
    """Evaluate one or more consecutive Bernstein pieces and their derivatives.

    ``controls`` is ``(pieces, degree + 1, 3)``.  A bare ``(8, 3)`` array is
    accepted as one degree-7 piece, which is the teacher/student trajectory
    layout.  Returns position, velocity, acceleration and jerk at ``time``.
    """
    controls = np.asarray(controls)
    if controls.ndim == 2:
        controls = controls[None]
    if controls.ndim != 3 or controls.shape[2] != 3:
        raise ValueError("Expected a (pieces, coefficients, 3) control block")
    time = np.atleast_1d(time)
    count = len(controls)
    span = duration / count
    degree = controls.shape[1]-1
    bounded = np.clip(time, 0, duration)
    which = np.minimum((bounded/span).astype(int), count-1)
    u = (bounded-which*span)/span
    outputs = []
    for order in range(4):
        coefficients = np.diff(controls, n=order, axis=1)
        scale = factorial(degree)/factorial(degree-order)/span**order
        outputs.append(np.einsum("ni,nij->nj",
                                basis(degree-order, u)*scale, coefficients[which]))
    outputs[0] += np.maximum(time-duration,0)[:,None]*outputs[1]
    return outputs


class SnapshotMap:
    def __init__(self, points):
        self.tree = cKDTree(points)
        self.domain = np.array([points.min(0)+.5, points.max(0)-.5])

    @classmethod
    def from_ply(cls, path):
        path = Path(path)
        with path.open("rb") as stream:
            count = None
            while True:
                line = stream.readline()
                if not line:
                    raise ValueError("Incomplete PLY header")
                if line.startswith(b"element vertex"):
                    count = int(line.split()[-1])
                if line.strip() == b"end_header":
                    break
            if count is None:
                raise ValueError("Missing PLY vertex count")
            points = np.memmap(path,mode="r",offset=stream.tell(),shape=(count,3),dtype="<f4")
        return cls(points)

    def distance(self, points):
        return self.tree.query(points)[0]-POINT_COVER
