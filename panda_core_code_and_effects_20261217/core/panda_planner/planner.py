"""Public generative planner: joint endpoints + optional geometry -> trajectories."""
from pathlib import Path
import copy
import tempfile
import time
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares
from threadpoolctl import threadpool_limits
from .io import read, save
from .paths import resource_root, resolve_weights
from .types import PlanResult, PlanningError
from .simulation import MultiWorld
from .distributed_sqp import DistributedSplineSQP
from .mpd.robot import PandaKinematics, Q_MIN, Q_MAX
from .mpd.config import control_counts, file_hash
from .mpd.spline import Spline
from .mpd.diffusion import load_model, Planner as DiffusionSampler
from .mpd.costs import MotionCost


def default_bases(arms):
    bases = np.tile(np.eye(4), (arms, 1, 1))
    if arms > 1:
        angles = np.pi + np.arange(arms)*2*np.pi/arms
        radius = max(.65, .12*arms)
        for i, a in enumerate(angles):
            bases[i, :3, 3] = [radius*np.cos(a), radius*np.sin(a), 0]
            bases[i, :3, :3] = Rotation.from_euler('z', a+np.pi).as_matrix()
    return bases


class GenerativePlanner:
    """Panda 7-DOF planner for 1--8 separately mounted arms.

    Planning/collision validation is always PyBullet-based. Both visualization
    backends share the returned trajectory; changing the viewer does not change
    the optimization or claim contact-solver equivalence.
    """
    def __init__(self, arms=1, bases=None, weights='default', duration=10., samples=12,
                 seed=20261001, config=None, payloads=None, device='cpu'):
        if not isinstance(arms, int) or not 1 <= arms <= 8:
            raise ValueError('arms must be an integer in [1, 8]')
        if not np.isfinite(duration) or duration <= 0 or not isinstance(samples, int) or samples < 1:
            raise ValueError('duration must be positive; samples must be a positive integer')
        self.arms = arms
        self.config = copy.deepcopy(config) if config is not None else read(resource_root()/'default_config.json')
        self.config.pop('benchmark', None)
        self.config['multi']['base_transforms'] = np.asarray(default_bases(arms) if bases is None else bases).tolist()
        self.config['multi'].update(duration=float(duration), samples_per_arm=samples, seed=int(seed))
        self.config['multi']['payloads'] = payloads if payloads is not None else [dict(enabled=False, size_m=[.06,.06,.08]) for _ in range(arms)]
        self.config['multi']['extra_obstacles'] = []
        priority=self.config['multi'].get('priority',list(range(arms)))
        if len(priority)!=arms:
            priority=list(range(arms))
        if sorted(priority)!=list(range(arms)):
            raise ValueError('priority must contain every arm index exactly once')
        self.config['multi']['priority']=priority
        if np.asarray(self.config['multi']['base_transforms']).shape != (arms,4,4):
            raise ValueError('bases must have shape (arms, 4, 4)')
        if not np.isfinite(self.config['multi']['base_transforms']).all():
            raise ValueError('bases must be finite')
        self.checkpoint = resolve_weights(weights)
        self.device = device
        self.model = self.norm = None

    def _joint_array(self, value, name):
        q = np.asarray(value, dtype=float)
        if q.shape == (7,) and self.arms == 1:
            q = q[None]
        if q.shape != (self.arms, 7) or not np.isfinite(q).all():
            raise ValueError(f'{name} must be a finite ({self.arms},7) joint array in radians')
        if np.any(q < Q_MIN) or np.any(q > Q_MAX):
            raise ValueError(f'{name} violates Panda joint bounds')
        return q

    def _configuration(self, obstacles):
        cfg = copy.deepcopy(self.config)
        items = []
        for o in ([] if obstacles is None else obstacles):
            item = o.as_dict() if hasattr(o, 'as_dict') else copy.deepcopy(o)
            if item.get('kind') not in ('box', 'sphere'):
                raise ValueError('Obstacles support box or sphere')
            center = np.asarray(item.get('center'), dtype=float)
            size = np.asarray(item.get('size') if item['kind']=='box' else item.get('radius'), dtype=float)
            if center.shape != (3,) or not np.isfinite(center).all() or not np.isfinite(size).all() or np.any(size <= 0):
                raise ValueError('Obstacle center/size must be finite, with positive dimensions')
            if item['kind']=='box' and size.shape != (3,) or item['kind']=='sphere' and size.shape != ():
                raise ValueError('Use size[3] for box or scalar radius for sphere')
            item['center'] = center.tolist()
            item['size' if item['kind']=='box' else 'radius'] = size.tolist()
            items.append(item)
        cfg['multi']['extra_obstacles'] = items
        return cfg

    def plan(self, start, goal, obstacles=None, points=201, log_dir=None):
        """Return q/dq/ddq/TCP and controls. Failed optimization is not relabeled success.

        Start/goal are joint angles [N,7]. Obstacles use WORLD-frame metres.
        The output sampling count does not reduce the internal collision audit.
        """
        start, goal = self._joint_array(start, 'start'), self._joint_array(goal, 'goal')
        if not isinstance(points, int) or points < 2:
            raise ValueError('points must be an integer >= 2')
        cfg = self._configuration(obstacles)
        temporary = tempfile.TemporaryDirectory(prefix='panda-plan-') if log_dir is None else None
        folder = Path(temporary.name if temporary else log_dir).expanduser().resolve()
        if not temporary and folder.exists() and any(folder.iterdir()):
            raise FileExistsError(folder)
        folder.mkdir(parents=True, exist_ok=True)
        try:
            with threadpool_limits(limits=1):
                return self._plan(cfg, start, goal, points, folder)
        finally:
            if temporary:
                temporary.cleanup()

    def _plan(self, cfg, start, goal, points, folder):
        began = time.perf_counter()
        torch.set_num_threads(cfg['threads'])
        with MultiWorld(cfg) as world:
            if not world.support_audit()['all_supported']:
                raise PlanningError('A base footprint lies outside the mounting table; adjust bases/table_size')
            margins = np.r_[np.full(2*self.arms, cfg['multi']['self_environment_margin']),
                             np.full(len(world.pair_groups), cfg['multi']['inter_arm_margin'])]
            for name, endpoint in [('start',start), ('goal',goal)]:
                gaps = world.clearance(endpoint)
                if np.any(gaps < margins-1e-6):
                    bad = np.where(gaps < margins-1e-6)[0]
                    raise PlanningError(f'{name} violates clearance: '+str([(world.groups[k],float(gaps[k])) for k in bad]))
            spline = Spline(control_counts(cfg, 'warehouse')[0], cfg['trajectory']['degree'], cfg['multi']['duration'])
            if self.model is None:
                self.model, self.norm, saved = load_model(self.checkpoint, self.device)
                if saved['network'] != cfg['network']:
                    raise ValueError('Checkpoint architecture does not match configuration')
            kin = PandaKinematics()
            candidates, generation_times = [], []
            with torch.no_grad():
                poses = kin.forward(torch.tensor(goal, dtype=torch.float64))['panda_grasptarget'].numpy()
            for i in range(self.arms):
                sampler = DiffusionSampler(cfg, self.model, MotionCost(cfg, 'warehouse', spline, self.norm, False))
                sampled = sampler.sample(start[i], poses[i,:3,3], poses[i,:3,:3], cfg['multi']['samples_per_arm'], cfg['multi']['seed']+1000*i, 'prior')
                candidates.append(sampled['full']); generation_times.append(sampled['planning_seconds'])
            candidates = np.asarray(candidates)
            np.savez_compressed(folder/'candidates.npz', controls=candidates)
            rankings = [np.argsort(np.linalg.norm(candidates[i,:,-1]-goal[i],axis=1)) for i in range(self.arms)]
            attempts=[]
            for attempt in range(min(cfg['multi']['candidate_attempts'], candidates.shape[1])):
                selection=[int(r[attempt]) for r in rankings]
                prior=np.stack([candidates[i,selection[i]] for i in range(self.arms)])
                optimizer=DistributedSplineSQP(world,spline,prior,start,goal,cfg,folder/f'attempt_{attempt:02d}')
                result=optimizer.solve(); optimizer.export_history()
                aq,av,aa=[x.swapaxes(0,1) for x in spline.evaluate(result['full'], result['phase'])]
                torques=np.asarray([world.inverse_dynamics(q,dq,ddq) for q,dq,ddq in zip(aq,av,aa)])
                torque_ratio=float(np.max(np.abs(torques)/np.asarray(cfg['simulation']['torque_limits'])))
                accepted=bool(result['accepted'] and torque_ratio<=1.)
                attempts.append(dict(attempt=attempt, selection=selection, success=accepted,
                    optimizer_seconds=result['seconds'], nominal_torque_ratio=torque_ratio,
                    minimum_clearance_m=result['gaps'].min(axis=0).tolist()))
                if accepted:
                    break
            phase=np.linspace(0,1,points)
            q,dq,ddq=[a.swapaxes(0,1) for a in spline.evaluate(result['full'],phase)]
            with torch.no_grad():
                xyz=world.frames(torch.tensor(q,dtype=torch.float64))['panda_grasptarget'][...,:3,3].numpy()
            report=dict(success=accepted, status='feasible' if accepted else 'optimization_failed',
                arms=self.arms, checkpoint=str(self.checkpoint), checkpoint_sha256=file_hash(self.checkpoint),
                generation_seconds_by_arm=generation_times, wall_seconds=time.perf_counter()-began,
                attempts=attempts, group_names=world.groups, audit_points=len(result['phase']),
                constraints='Joint limits, analytic derivative control bounds, discrete native-mesh clearances, sampled nominal inverse-dynamics torque limits.',
                dynamics_executed=False, method='Single-arm diffusion priors + distributed spline SQP')
            save(folder/'report.json',report);save(folder/'config.json',cfg)
            return PlanResult(phase*spline.duration,q,dq,ddq,xyz,result['full'],accepted,report,cfg)

    def plan_to_pose(self, start, goal_position, goal_rotation, obstacles=None, **kwargs):
        """WORLD-frame TCP goal poses; bounded URDF IK selects joint endpoints."""
        start=self._joint_array(start,'start')
        position=np.asarray(goal_position,float).reshape(self.arms,3)
        rotation=np.asarray(goal_rotation,float).reshape(self.arms,3,3)
        if not np.isfinite(position).all() or not np.isfinite(rotation).all() or not np.allclose(rotation.swapaxes(-1,-2)@rotation,np.eye(3),atol=1e-6) or not np.allclose(np.linalg.det(rotation),1.,atol=1e-6):
            raise ValueError('Finite positions and SO(3) rotations are required')
        kin=PandaKinematics(); goals=[]
        for i,T in enumerate(np.asarray(self.config['multi']['base_transforms'])):
            p=T[:3,:3].T@(position[i]-T[:3,3]); R=T[:3,:3].T@rotation[i]
            def tensor_residual(x):
                pose=kin.forward(x)['panda_grasptarget']
                return torch.cat([(pose[:3,3]-torch.as_tensor(p))/.1,((pose[:3,:3]-torch.as_tensor(R))/.3).reshape(-1)])
            def residual(x):
                return tensor_residual(torch.tensor(x,dtype=torch.float64)).detach().numpy()
            def jacobian(x):
                return torch.autograd.functional.jacobian(tensor_residual,torch.tensor(x,dtype=torch.float64),vectorize=True).numpy()
            fit=least_squares(residual,start[i],jac=jacobian,bounds=(Q_MIN,Q_MAX),max_nfev=300,ftol=1e-11,xtol=1e-11,gtol=1e-11)
            if np.linalg.norm(residual(fit.x)[:3])>.005 or np.linalg.norm(residual(fit.x)[3:])>.01:
                raise PlanningError(f'No IK solution found for Arm {i+1}; supply a joint-space goal or another start seed')
            goals.append(fit.x)
        return self.plan(start,np.asarray(goals),obstacles=obstacles,**kwargs)
