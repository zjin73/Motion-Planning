"""Reusable mounting configurations; no recorded trajectories or case datasets.

Historical representative layouts: fixed 1/2/3 arms; perturbed rings for 4/5/6/8.
The existing planner resource directory and checkpoint must be supplied explicitly.
"""
from pathlib import Path
import os
import sys
import numpy as np

SUPPORTED_ARMS=(1,2,3,4,5,6,8)
RADIAL_RANGES={4:(.61,.73),5:(.78,.84),6:(.82,.88),8:(.92,.98)}

def base_transforms(arms, *, seed=0, randomized=True, exact_inward=False):
    """Return (N,4,4) fixed mounting poses in metres/radians.

    exact_inward=False reproduces the small yaw perturbations of historical
    random layouts; True points the local +x axis exactly toward the centre.
    All bases remain fixed during execution. No endpoint-feasibility filtering
    is performed by this layout function.
    """
    if arms not in SUPPORTED_ARMS:raise ValueError(f'Choose {SUPPORTED_ARMS}; seven arms excluded')
    result=np.tile(np.eye(4),(arms,1,1))
    if arms==1:return result
    theta=np.pi+np.arange(arms)*2*np.pi/arms
    yaw_noise=np.zeros(arms)
    if arms in (2,3):radius=np.full(arms,.55 if arms==2 else .62)
    else:
        lo,hi=RADIAL_RANGES[arms]
        if randomized:
            rng=np.random.default_rng(seed)
            bound=.08 if arms==8 else .12
            theta=theta+rng.uniform(-bound,bound,arms)+rng.uniform(-.2,.2)
            radius=rng.uniform(lo,hi,arms)
            yaw_noise=rng.uniform(-.055,.055,arms)
        else:radius=np.full(arms,(lo+hi)/2)
    for i in range(arms):
        yaw=theta[i]+np.pi+(0. if exact_inward else yaw_noise[i])
        c,s=np.cos(yaw),np.sin(yaw)
        result[i,:3,:3]=[[c,-s,0],[s,c,0],[0,0,1]]
        result[i,:3,3]=[radius[i]*np.cos(theta[i]),radius[i]*np.sin(theta[i]),0]
    return result

def configure_runtime(resources, weights_directory=None):
    """Point to external Panda assets/configs and optional weight directory."""
    resources=Path(resources).expanduser().resolve()
    for name in ('default_config.json','robots/panda/panda.urdf','assets/panda_sphere_config.yaml'):
        if not (resources/name).is_file():raise FileNotFoundError(resources/name)
    os.environ['PANDA_PLANNER_RESOURCES']=str(resources)
    if weights_directory is not None:
        os.environ['PANDA_PLANNER_WEIGHTS']=str(Path(weights_directory).expanduser().resolve())
    path=str(Path(__file__).resolve().parent/'core')
    if path not in sys.path:sys.path.insert(0,path)

def make_planner(arms, *, checkpoint, resources, seed=0, randomized=True,
                 exact_inward=False, config=None, payloads=None, duration=10., samples=12):
    """Create the copied core planner; start/goal/obstacles are provided by caller.

    Usage: planner=make_planner(...); result=planner.plan(start,goal,obstacles).
    These generated layouts are not the exact historical cases shown in effects/.
    """
    configure_runtime(resources)
    from panda_planner import GenerativePlanner
    return GenerativePlanner(arms=arms,bases=base_transforms(arms,seed=seed,
        randomized=randomized,exact_inward=exact_inward),weights=checkpoint,
        seed=seed,config=config,payloads=payloads,duration=duration,samples=samples)
