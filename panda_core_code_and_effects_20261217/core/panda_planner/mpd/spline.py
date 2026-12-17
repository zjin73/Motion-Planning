from __future__ import annotations
import numpy as np
import torch
from scipy.interpolate import BSpline

class Spline:
    """Eqs. 19-26: fixed quintic clamped basis and analytic derivatives."""
    def __init__(self, count, degree=5, duration=10.0):
        if count < 7 or count <= degree or duration <= 0:
            raise ValueError("Invalid spline dimensions or duration")
        self.count, self.degree, self.duration = count, degree, duration
        interior = np.linspace(0, 1, count - degree + 1)[1:-1]
        self.knots = np.r_[np.zeros(degree + 1), interior, np.ones(degree + 1)]
        self.curve = BSpline(self.knots, np.eye(count), degree, extrapolate=False)
        self._cache = {}

    def basis(self, points=128, derivative=0):
        phase = np.linspace(0, 1, points) if np.isscalar(points) else np.asarray(points)
        return self.curve(phase, nu=derivative)

    def augment(self, free, start):
        if torch.is_tensor(free):
            start = torch.as_tensor(start, dtype=free.dtype, device=free.device)
            start = start.expand(*free.shape[:-2], 7)
            return torch.cat([start.unsqueeze(-2).expand(*start.shape[:-1], 3, 7),
                              free[..., :-1, :], free[..., -1:, :].expand(*free.shape[:-2], 3, 7)], -2)
        start = np.broadcast_to(start, (*free.shape[:-2], 7))
        return np.concatenate([np.repeat(start[..., None, :], 3, -2), free[..., :-1, :],
                               np.repeat(free[..., -1:, :], 3, -2)], -2)

    def extract(self, full):
        return np.concatenate([full[..., 3:-3, :], full[..., -1:, :]], axis=-2)

    def evaluate(self, full, points=128, phase=False):
        values = []
        for order in range(3):
            B = self.basis(points, order) / (1 if phase else self.duration ** order)
            if torch.is_tensor(full):
                key = (points, order, phase, str(full.device), full.dtype) if np.isscalar(points) else None
                if key not in self._cache:
                    tensor = torch.as_tensor(B, dtype=full.dtype, device=full.device)
                    if key is not None:
                        self._cache[key] = tensor
                else:
                    tensor = self._cache[key]
                values.append(torch.einsum("tn,...nd->...td", tensor, full))
            else:
                values.append(np.einsum("tn,...nd->...td", B, full))
        return tuple(values)

    def fit(self, path):
        # RRT local edges are geometric samples, never the dynamic execution model.
        dense = [path[0]]
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(np.ceil(np.linalg.norm(b-a) / 0.035)))
            dense.extend(a + (b-a) * (i/n) for i in range(1, n+1))
        path = np.asarray(dense)
        arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        if arc[-1] < 1e-8:
            raise ValueError("Degenerate path")
        B = self.basis(arc / arc[-1])
        full = np.zeros((self.count, 7))
        full[:3], full[-3:] = path[0], path[-1]
        free = np.arange(3, self.count-3)
        fixed = np.r_[0:3, self.count-3:self.count]
        design = B[:, free]
        target = path - B[:, fixed] @ full[fixed]
        full[free] = np.linalg.lstsq(np.vstack([design, 1e-4*np.eye(len(free))]),
                                   np.vstack([target, np.zeros((len(free), 7))]), rcond=None)[0]
        return full
