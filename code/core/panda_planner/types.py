"""Public request/result types; trajectories always use [time, arm, joint]."""
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from .io import save, read


@dataclass(frozen=True)
class BoxObstacle:
    center: object
    size: object

    def as_dict(self):
        return dict(kind='box', center=list(self.center), size=list(self.size))


@dataclass(frozen=True)
class SphereObstacle:
    center: object
    radius: float

    def as_dict(self):
        return dict(kind='sphere', center=list(self.center), radius=float(self.radius))


class PlanningError(RuntimeError):
    """Geometrically invalid task endpoints or an unreachable pose target."""


@dataclass
class PlanResult:
    time: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    ddq: np.ndarray
    tcp: np.ndarray
    controls: np.ndarray
    success: bool
    report: dict
    config: dict = field(repr=False)

    def save(self, folder):
        folder = Path(folder).expanduser().resolve()
        if folder.exists() and any(folder.iterdir()):
            raise FileExistsError(folder)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'trajectory.npz', time=self.time, q=self.q, dq=self.dq,
                            ddq=self.ddq, tcp=self.tcp, controls=self.controls)
        save(folder/'report.json', dict(self.report, success=bool(self.success)))
        save(folder/'config.json', self.config)
        return folder

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        with np.load(folder/'trajectory.npz', allow_pickle=False) as data:
            values = {k:data[k].copy() for k in ('time', 'q', 'dq', 'ddq', 'tcp', 'controls')}
        report = read(folder/'report.json')
        return cls(**values, success=bool(report['success']), report=report, config=read(folder/'config.json'))

    def visualize(self, backend='pybullet', out='outputs/visualization', **options):
        from .visualization import visualize
        return visualize(self, backend=backend, out=out, **options)

    def simulate(self, backend='pybullet', out='outputs/simulation'):
        from .execution import simulate
        return simulate(self, backend=backend, out=out)
