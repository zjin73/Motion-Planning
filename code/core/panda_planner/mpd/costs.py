from __future__ import annotations
import numpy as np
import torch
from .robot import PandaKinematics, Q_MIN, Q_MAX, DQ_MAX, DDQ_MAX, environment_sdf, scene_geometry

class Normalizer:
    def __init__(self,lower,upper,position_lower,position_upper,start_lower=None,start_upper=None):
        self.lower=np.asarray(lower)
        self.upper=np.asarray(upper)
        self.position_lower=np.asarray(position_lower)
        self.position_upper=np.asarray(position_upper)
        self.start_lower=np.asarray(lower if start_lower is None else start_lower)
        self.start_upper=np.asarray(upper if start_upper is None else start_upper)

    @classmethod
    def fit(cls,cp,positions):
        lo,hi=cp.min(axis=(0,1)),cp.max(axis=(0,1))
        return cls(lo,np.maximum(hi,lo+1e-6),positions.min(0),np.maximum(positions.max(0),positions.min(0)+1e-6))

    def constants(self,x):
        if torch.is_tensor(x):
            return [torch.as_tensor(v,dtype=x.dtype,device=x.device) for v in [self.lower,self.upper]]
        return self.lower,self.upper

    def normalize(self,q):
        lo,hi=self.constants(q)
        return 2*(q-lo)/(hi-lo)-1

    def physical(self,z):
        lo,hi=self.constants(z)
        return lo+(z+1)*(hi-lo)/2

    def position(self,p):
        return 2*(p-self.position_lower)/(self.position_upper-self.position_lower)-1

    def start(self,q):
        return 2*(q-self.start_lower)/(self.start_upper-self.start_lower)-1

    def as_dict(self):
        return {k:v.tolist() for k,v in vars(self).items()}

class MotionCost:
    """Paper Sec. III-G costs; exact autograd chain through spline and URDF FK.

    Use the paper's squared phase velocity/acceleration, not the inconsistent
    non-squared norms in the public code. No torque/MPC objective is added.
    """
    def __init__(self,cfg,scene,spline,normalizer,extra=False):
        self.cfg,self.spline,self.norm=cfg,spline,normalizer
        self.robot=PandaKinematics()
        self.objects=scene_geometry(scene,extra)

    def components(self,z,start,goal_position,goal_rotation):
        cfg=self.cfg
        points=cfg["trajectory"]["points"]
        T=self.spline.duration
        q,v,a=self.spline.evaluate(self.spline.augment(self.norm.physical(z),start),points,phase=True)
        def tensor(x):
            return torch.as_tensor(x,dtype=z.dtype,device=z.device)
        def integral(x):
            return torch.trapezoid(x,dx=1/(points-1),dim=-1)*T
        frames=self.robot.forward(q)
        centers,radii,ids=self.robot.sphere_centers(frames)
        clearance=environment_sdf(centers,self.objects)-radii
        env=torch.relu(cfg["guidance"]["margin"]-clearance).sum(-1)
        self_penalties=[]
        for first,others in self.robot.self_links.items():
            for second in others:
                ca,cb=centers[...,ids[first],:],centers[...,ids[second],:]
                dist=torch.linalg.vector_norm(ca.unsqueeze(-2)-cb.unsqueeze(-3),dim=-1)
                gap=dist-radii[ids[first]][:,None]-radii[ids[second]][None,:]
                self_penalties.append(torch.relu(cfg["guidance"]["margin"]-gap).flatten(-2).amax(-1))
        self_cost=torch.stack(self_penalties,-1).amax(-1)
        # Bounds on time derivatives transformed to phase (linear phase-time map).
        limits=torch.zeros_like(q[...,0])
        for signal,low,high in [(q,tensor(Q_MIN)+.03,tensor(Q_MAX)-.03),
                                (v,-tensor(DQ_MAX)*T,tensor(DQ_MAX)*T),
                                (a,-tensor(DDQ_MAX)*T*T,tensor(DDQ_MAX)*T*T)]:
            limits=limits+.5*(torch.relu(low-signal).square()+torch.relu(signal-high).square()).sum(-1)
        ee=frames["panda_grasptarget"][:,-1]
        p_error=ee[:,:3,3]-tensor(goal_position)
        R=tensor(goal_rotation)@ee[:,:3,:3].transpose(-1,-2)
        skew=torch.stack([R[:,2,1]-R[:,1,2],R[:,0,2]-R[:,2,0],R[:,1,0]-R[:,0,1]],-1)/2
        sine=torch.linalg.vector_norm(skew,dim=-1)
        cosine=(R.diagonal(dim1=-2,dim2=-1).sum(-1)-1)/2
        angle=torch.atan2(sine,cosine)
        parts={"collision":integral(env+self_cost),"limits":integral(limits),
               "task":.5*(p_error.square().sum(-1)+angle.square()),
               "velocity":integral(.5*v.square().sum(-1)),
               "acceleration":integral(.5*a.square().sum(-1))}
        total=sum(cfg["guidance"]["weights"][k]*v for k,v in parts.items())
        return total,parts

    def gradient(self,z,start,goal_position,goal_rotation):
        with torch.enable_grad():
            variable=z.detach().requires_grad_(True)
            total,parts=self.components(variable,start,goal_position,goal_rotation)
            if self.cfg["guidance"].get("author_terminal_guard",False):
                # Explicit source-code ablation: only task cost may move the
                # terminal control point. This modified vector field is NOT
                # the full gradient of the reported scalar objective.
                task=self.cfg["guidance"]["weights"]["task"]*parts["task"]
                task_gradient=torch.autograd.grad(task.sum(),variable,retain_graph=True)[0]
                gradient=torch.autograd.grad(total.sum(),variable)[0]
                gradient[:,-1]=task_gradient[:,-1]
            else:
                gradient=torch.autograd.grad(total.sum(),variable)[0]
        if not torch.isfinite(gradient).all():
            raise FloatingPointError("Non-finite guidance gradient")
        return gradient.detach(),total.detach(),{k:v.detach() for k,v in parts.items()}
