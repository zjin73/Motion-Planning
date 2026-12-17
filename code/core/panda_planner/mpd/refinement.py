"""Explicit workflow adaptation: learned proposal + endpoint IK + native-mesh SQP.

This is not the paper's 12-step MPD sampler. The original sampler is unchanged.
All optimization variables are quintic B-spline coefficients, not interpolated
robot states. Endpoint IK sees only the requested pose and proposal/random seeds.
"""
from __future__ import annotations
import time
import numpy as np
import pybullet as p
import torch
from scipy.optimize import minimize, least_squares, Bounds, LinearConstraint
from scipy.spatial.transform import Rotation
from .robot import PandaKinematics,Q_MIN,Q_MAX,DQ_MAX,DDQ_MAX


def validate_task(start,position,rotation):
    start,position,rotation=[np.asarray(v,dtype=float) for v in [start,position,rotation]]
    if start.shape!=(7,) or position.shape!=(3,) or rotation.shape!=(3,3):
        raise ValueError("Expected start[7], goal_position[3], goal_rotation[3,3]")
    if not all(np.isfinite(v).all() for v in [start,position,rotation]):
        raise ValueError("Task values must be finite")
    if np.any(start<Q_MIN) or np.any(start>Q_MAX):raise ValueError("Start violates joint bounds")
    if not np.allclose(rotation.T@rotation,np.eye(3),atol=1e-5) or abs(np.linalg.det(rotation)-1)>1e-5:
        raise ValueError("Goal rotation must be in SO(3)")
    return start,position,rotation


class NativeDistance:
    """Minimum native collision distance and its geometric feature gradient.

    Bullet provides closest points and outward normal. Differentiating the
    active feature gives n^T(J_A-J_B); link Jacobians come from the exact URDF.
    This derivative is piecewise smooth, not a continuous collision certificate.
    Uses a dedicated planning World: reset-based queries never touch execution.
    """
    def __init__(self,world):
        self.world=world
        self.kin=PandaKinematics()
        self.names={v:k for k,v in world.links.items()}

    def contacts(self,q,cutoff=.12):
        w=self.world;w.reset(q);items=[]
        for obj in w.obstacles:
            items.extend(c for c in p.getClosestPoints(w.robot,obj,cutoff,physicsClientId=w.client)
                         if not (obj==w.mounting_object and c[3]==-1))
        for a,b in w.self_pairs:
            items.extend(p.getClosestPoints(w.robot,w.robot,cutoff,linkIndexA=a,linkIndexB=b,physicsClientId=w.client))
        return min(items,key=lambda c:c[8]) if items else None

    def evaluate(self,q):
        q=np.atleast_2d(q)
        active=[self.contacts(row) for row in q]
        distances=np.array([c[8] if c is not None else .12 for c in active])
        variable=torch.tensor(q,dtype=torch.float64,requires_grad=True)
        frames=self.kin.forward(variable)
        detached={name:value.detach().numpy() for name,value in frames.items()}
        grouped={}
        for i,c in enumerate(active):
            if c is None:continue
            for link,point,sign in [(c[3],c[5],1.)]+([(c[4],c[6],-1.)] if c[2]==self.world.robot else []):
                name=self.names[link];T=detached[name][i]
                local=T[:3,:3].T@(np.asarray(point)-T[:3,3])
                grouped.setdefault(name,[]).append((i,local,sign*np.asarray(c[7])))
        value=variable.sum()*0
        for name,rows in grouped.items():
            ids=[r[0] for r in rows]
            local=torch.tensor(np.array([r[1] for r in rows]),dtype=torch.float64)
            normal=torch.tensor(np.array([r[2] for r in rows]),dtype=torch.float64)
            T=frames[name][ids]
            points=torch.einsum("nij,nj->ni",T[:,:3,:3],local)+T[:,:3,3]
            value=value+(points*normal).sum()
        gradient=torch.autograd.grad(value,variable)[0].detach().numpy()
        return distances,gradient


class PoseIK:
    """Bounded pose least-squares with exact URDF derivatives."""
    def __init__(self,world,options):
        self.world,self.options=world,options
        self.kin=PandaKinematics()

    def solve(self,position,rotation,seeds):
        solutions=[];records=[]
        for seed_id,seed in enumerate(seeds):
            cached={}
            def compute(q):
                key=q.tobytes()
                if key not in cached:
                    x=torch.tensor(q,dtype=torch.float64,requires_grad=True)
                    def residual(value):
                        T=self.kin.forward(value)["panda_grasptarget"]
                        return torch.cat([(T[:3,3]-torch.tensor(position))/.1,
                            ((T[:3,:3]-torch.tensor(rotation))/np.sqrt(2)/.3).reshape(-1)])
                    r=residual(x)
                    J=torch.autograd.functional.jacobian(residual,x,vectorize=True)
                    cached.clear();cached[key]=(r.detach().numpy(),J.detach().numpy())
                return cached[key]
            before=time.perf_counter()
            fit=least_squares(lambda q:compute(q)[0],np.clip(seed,Q_MIN+1e-6,Q_MAX-1e-6),
                jac=lambda q:compute(q)[1],bounds=(Q_MIN+1e-7,Q_MAX-1e-7),
                max_nfev=self.options["ik_max_evaluations"],ftol=1e-10,xtol=1e-10,gtol=1e-10)
            pos,R=self.world.fk(fit.x)
            ep=float(np.linalg.norm(pos-position));er=float(Rotation.from_matrix(rotation@R.T).magnitude())
            gap=self.world.clearance(fit.x)
            valid=ep<.001 and er<.005 and gap>=self.options["collision_margin"]
            records.append(dict(seed=seed_id,position_error=ep,orientation_error=er,clearance=gap,
                                accepted=valid,evaluations=fit.nfev,seconds=time.perf_counter()-before))
            if valid and not any(np.linalg.norm(fit.x-s)<.1 for s in solutions):solutions.append(fit.x)
            if len(solutions)>=self.options["ik_solutions"]:break
        return solutions,records


class SplineSQP:
    """Fixed-endpoint quadratic objective, linear derivative bounds, mesh constraints."""
    def __init__(self,world,spline,prior_full,start,goal,options):
        self.world,self.spline,self.options=world,spline,options
        self.native=NativeDistance(world)
        self.fixed=np.zeros((spline.count,7));self.fixed[:3]=start;self.fixed[-3:]=goal
        self.inner=np.arange(3,spline.count-3)
        phase=np.linspace(0,1,128);self.B=spline.basis(phase)
        self.reference=self.B@prior_full
        self.matrices=[spline.basis(phase,d)/spline.duration**d for d in range(3)]
        self.scales=[Q_MAX-Q_MIN,DQ_MAX,DDQ_MAX]
        self.weights=[options["tracking_weight"],options["velocity_weight"],options["acceleration_weight"]]
        self.integration=np.ones(128)/127;self.integration[[0,-1]]*=.5
        self.constraints=[]
        for order,limit in [(1,DQ_MAX),(2,DDQ_MAX)]:
            # Derivative control coefficients bound the entire continuous-time
            # derivative curve by the B-spline convex-hull property.
            D=spline.curve.derivative(order).c[:spline.count-order]/spline.duration**order
            A=np.kron(D[:,self.inner],np.eye(7));offset=(D@self.fixed).ravel()
            self.constraints.append(LinearConstraint(A,np.tile(-limit,len(D))-offset,np.tile(limit,len(D))-offset))
        self.bounds=Bounds(np.tile(Q_MIN,len(self.inner)),np.tile(Q_MAX,len(self.inner)))
        self.trace=[]
        self.iterates=[]
        self.iterate_trace_indices=[]

    def full(self,x):
        result=self.fixed.copy();result[self.inner]=x.reshape(-1,7);return result

    def objective(self,x):
        full=self.full(x);value=0.;gradient=np.zeros((len(self.inner),7))
        for order,(matrix,scale,weight) in enumerate(zip(self.matrices,self.scales,self.weights)):
            error=matrix@full-(self.reference if order==0 else 0.)
            weighted=error/scale**2*self.integration[:,None]
            value+=.5*weight*np.sum(error*weighted)
            gradient+=weight*matrix[:,self.inner].T@weighted
        return float(value),gradient.ravel()

    def solve(self,initial):
        before=time.perf_counter()
        x=np.clip(initial[self.inner],Q_MIN,Q_MAX).ravel()
        projection=minimize(self.objective,x,jac=True,method="SLSQP",bounds=self.bounds,
            constraints=self.constraints,options=dict(maxiter=150,ftol=1e-9))
        x=projection.x;projected=self.full(x)
        phases=np.linspace(0,1,self.options["initial_collision_points"])
        best=None;status=[]
        for refinement in range(self.options["refinement_rounds"]):
            B=self.spline.basis(phases);cache={}
            def collision(z):
                key=z.tobytes()
                if key not in cache:
                    q=B@self.full(z)
                    gap,grad=self.native.evaluate(q)
                    J=(B[:,self.inner,None]*grad[:,None,:]).reshape(len(phases),-1)
                    cache.clear();cache[key]=(gap-self.options["collision_margin"],J)
                return cache[key]
            iteration=0
            def callback(z):
                nonlocal iteration
                gap,_=collision(z);objective,_=self.objective(z)
                self.trace.append(dict(round=refinement,iteration=iteration,objective=objective,
                    min_clearance=float(gap.min()+self.options["collision_margin"]),
                    constraint_violation=float(np.maximum(-gap,0).max()),seconds=time.perf_counter()-before))
                if iteration%10==0:
                    self.iterates.append(self.full(z));self.iterate_trace_indices.append(len(self.trace)-1)
                iteration+=1
            fit=minimize(self.objective,x,jac=True,method="SLSQP",bounds=self.bounds,
                constraints=[*self.constraints,dict(type="ineq",fun=lambda z:collision(z)[0],jac=lambda z:collision(z)[1])],
                callback=callback,options=dict(maxiter=self.options["max_sqp_iterations"],ftol=1e-8))
            x=fit.x;full=self.full(x)
            dense_phase=np.linspace(0,1,self.options["verification_points"])
            q,dq,ddq=self.spline.evaluate(full,dense_phase)
            gaps=np.array([self.world.clearance(row) for row in q])
            limits=bool(np.all(q>=Q_MIN-1e-7) and np.all(q<=Q_MAX+1e-7) and
                np.all(np.abs(dq)<=DQ_MAX+1e-6) and np.all(np.abs(ddq)<=DDQ_MAX+1e-6))
            continuous_violation=max(float(max(np.maximum(c.lb-c.A@x,0).max(),np.maximum(c.A@x-c.ub,0).max())) for c in self.constraints)
            limits=limits and continuous_violation<=1e-6
            margin_ok=bool(gaps.min()>=self.options["collision_margin"]-1e-6)
            status.append(dict(round=refinement,solver_success=bool(fit.success),message=fit.message,
                iterations=int(fit.nit),constraint_points=len(phases),dense_min_clearance=float(gaps.min()),limits_ok=limits,
                continuous_derivative_bound_violation=continuous_violation,dense_margin_satisfied=margin_ok))
            if margin_ok and limits:
                best=full;break
            violations=np.flatnonzero(gaps<self.options["collision_margin"])
            if not len(violations):break
            # Add the worst missed samples (no interpolation of robot kinematics).
            ids=violations[np.argsort(gaps[violations])[:24]]
            phases=np.unique(np.r_[phases,dense_phase[ids]])
        return dict(full=self.full(x),projected=projected,accepted=best is not None,
            trace=self.trace,status=status,seconds=time.perf_counter()-before,
            iterates=np.asarray(self.iterates),iterate_trace_indices=self.iterate_trace_indices,
            objective=self.objective(x)[0],projection_success=bool(projection.success))
