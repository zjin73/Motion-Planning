from __future__ import annotations
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
import yaml
import pybullet_data
from scipy.spatial.transform import Rotation
from .config import ROOT

Q_MIN = np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-0.0175,-2.8973])
Q_MAX = np.array([2.8973,1.7628,2.8973,-0.0698,2.8973,3.7525,2.8973])
DQ_MAX = np.array([2.175,2.175,2.175,2.175,2.61,2.61,2.61])
DDQ_MAX = np.array([15,7.5,10,12.5,15,20,20])
URDF = ROOT / "robots/panda/panda.urdf"

class PandaKinematics:
    """Batched differentiable FK from the same URDF loaded by PyBullet.

    All URDF joint origins, axes and fixed transforms are retained. No DH
    approximation or interpolation of end-effector positions is used.
    """
    def __init__(self, urdf=None):
        tree = ET.parse(URDF if urdf is None else urdf).getroot()
        self.joints = []
        for joint in tree.findall("joint"):
            origin = joint.find("origin")
            xyz = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            rpy = np.fromstring(origin.get("rpy", "0 0 0"), sep=" ") if origin is not None else np.zeros(3)
            T = np.eye(4)
            T[:3,:3], T[:3,3] = Rotation.from_euler("xyz", rpy).as_matrix(), xyz
            axis_node = joint.find("axis")
            axis = np.fromstring(axis_node.get("xyz"), sep=" ") if axis_node is not None else np.array([0.,0.,1.])
            axis = axis / np.linalg.norm(axis) if np.linalg.norm(axis)>0 else np.array([0.,0.,1.])
            name = joint.get("name")
            index = int(name[-1])-1 if name.startswith("panda_joint") and name[-1] in "1234567" else None
            self.joints.append((joint.find("parent").get("link"), joint.find("child").get("link"),
                                joint.get("type"), T, axis, index))
        spheres = yaml.safe_load((ROOT / "assets/panda_sphere_config.yaml").read_text())
        self.self_links = spheres.pop("self_collision")
        self.spheres = spheres
        self._constants = {}

    def forward(self, q):
        key = (q.dtype, str(q.device))
        if key not in self._constants:
            self._constants[key] = [(torch.as_tensor(T, dtype=q.dtype, device=q.device),
                                     torch.as_tensor(axis, dtype=q.dtype, device=q.device))
                                    for _,_,_,T,axis,_ in self.joints]
        I = torch.eye(4, dtype=q.dtype, device=q.device).expand(*q.shape[:-1],4,4)
        frames = {"panda_link0": I}
        for spec, (origin, axis) in zip(self.joints, self._constants[key]):
            parent, child, kind, _, _, idx = spec
            if kind == "fixed":
                motion = I
            elif kind in ("revolute", "continuous"):
                angle = q[...,idx]
                x,y,z = axis
                zero = torch.zeros_like(x)
                K = torch.stack([zero,-z,y,z,zero,-x,-y,x,zero]).reshape(3,3)
                R = torch.eye(3,dtype=q.dtype,device=q.device) + torch.sin(angle)[...,None,None]*K + (1-torch.cos(angle))[...,None,None]*(K@K)
                top = torch.cat([R, torch.zeros(*q.shape[:-1],3,1,dtype=q.dtype,device=q.device)],-1)
                motion = torch.cat([top,I[...,3:4,:]],-2)
            elif kind == "prismatic":
                motion = I.clone()
                motion[..., :3,3] = axis * 0.04
            else:
                raise ValueError(kind)
            frames[child] = frames[parent] @ origin @ motion
        return frames

    def sphere_centers(self, frames):
        centers, radii, indices = [], [], {}
        offset = 0
        for link, rows in self.spheres.items():
            T = frames[link]
            values = torch.as_tensor(rows, dtype=T.dtype, device=T.device)
            centers.append(torch.einsum("...ij,nj->...ni", T[...,:3,:3], values[:,:3]) + T[...,:3,3].unsqueeze(-2))
            radii.append(values[:,3])
            indices[link] = np.arange(offset, offset+len(rows))
            offset += len(rows)
        return torch.cat(centers,-2), torch.cat(radii), indices

def scene_geometry(scene, extra=False):
    """Geometry transcribed from the authors' EnvSpheres3D/EnvWarehouse."""
    if scene == "spheres3d":
        centers = [[-.4,.4,.85],[-.45,-.35,.45],[-.55,.25,0],[.55,.45,0],[.65,.45,.55],
                   [.75,-.5,.25],[.3,-.45,.5],[.45,.1,.9],[.1,-.4,0],[.1,.55,.35]]
        objects = [dict(kind="sphere", center=c, radius=.15, extra=False) for c in centers]
        if extra:
            objects += [dict(kind="sphere", center=c, radius=.15, extra=True) for c in
                        [[.25,0,0],[-.35,.5,.3],[.75,0,0],[-.25,-.5,0],[-.25,-.5,.75],[-.25,0,.75]]]
        return objects
    if scene != "warehouse":
        raise ValueError(scene)
    boxes = [([.45,0,-.4],[.90,.56,.8]), ([.4,-.6,-.27],[.8,.28,1.06])]
    shift = np.array([0,.43,-.8])
    local = [([.01,.14,1.025],[.02,.28,2.05]),([.79,.14,1.025],[.02,.28,2.05]),
             ([.4,.29,1.025],[.76,.02,2.05]),([.4,.14,.0075],[.76,.28,.015]),
             ([.4,.14,2.0425],[.76,.28,.015])]
    height = .8275
    local.append(([.4,.14,height],[.76,.28,.015]))
    for step in [.23,.255,.225,.225]:
        height += step
        local.append(([.4,.14,height],[.76,.28,.015]))
    boxes += [((np.asarray(c)+shift).tolist(),s) for c,s in local]
    objects = [dict(kind="box",center=c,size=s,extra=False) for c,s in boxes]
    if extra:
        objects += [dict(kind="box",center=c,size=s,extra=True) for c,s in
                    [([.85,.1,.125],[.1,.25,.25]),([.6,-.15,.25],[.25,.25,.5])]]
    return objects

def environment_sdf(points, objects):
    distances = []
    for obj in objects:
        center = torch.as_tensor(obj["center"], dtype=points.dtype, device=points.device)
        delta = points - center
        if obj["kind"] == "sphere":
            d = torch.linalg.vector_norm(delta,dim=-1) - obj["radius"]
        else:
            half = torch.as_tensor(obj["size"],dtype=points.dtype,device=points.device)/2
            v = delta.abs() - half
            d = torch.linalg.vector_norm(torch.relu(v),dim=-1) + v.amax(-1).clamp(max=0)
        distances.append(d)
    return torch.stack(distances,-1).amin(-1)
