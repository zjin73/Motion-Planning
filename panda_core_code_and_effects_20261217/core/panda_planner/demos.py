"""Load verified historical spline plans without sampling or optimization."""
import numpy as np
import torch
from .types import PlanResult
from .paths import case_path
from .io import read
from .mpd.spline import Spline
from .mpd.robot import PandaKinematics


def load_demo(case='trial_001',points=201):
    if not isinstance(points,int) or points<2:raise ValueError('points must be an integer >= 2')
    source=case_path(case);cfg=read(source/'executed_config.json');summary=read(source/'summary.json')
    with np.load(source/'planning.npz') as data:controls=data['full'].copy()
    phase=np.linspace(0,1,points);duration=cfg['multi']['duration']
    spline=Spline(controls.shape[1],cfg['trajectory']['degree'],duration)
    q,dq,ddq=[x.swapaxes(0,1) for x in spline.evaluate(controls,phase)]
    with torch.no_grad():
        poses=PandaKinematics().forward(torch.tensor(q,dtype=torch.float64))['panda_grasptarget']
        base=torch.tensor(cfg['multi']['base_transforms'],dtype=torch.float64)
        tcp=(base@poses)[...,:3,3].numpy()
    report=dict(kind='bundled_historical_plan',case=case,success=summary['success'],
                historical_execution_success=summary['success'],new_simulation=False,
                source='Packaged eight-arm original experiment; analytic resampling of its stored spline')
    return PlanResult(phase*duration,q,dq,ddq,tcp,controls,bool(summary['success']),report,cfg)
