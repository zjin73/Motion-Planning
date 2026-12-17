"""Multiple individually loaded Panda arms sharing one physical PyBullet world.

Collision distances use PyBullet's original URDF collision meshes. Their
piecewise analytic derivatives differentiate the URDF chain at the active
closest-point witnesses; no interpolated Cartesian kinematics are used.
"""
from pathlib import Path
import hashlib
import json
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pybullet as p
import pybullet_data
import torch
from scipy.spatial.transform import Rotation

from .paths import cache_root
ROOT = cache_root()
from .mpd import robot as robot_module
from .mpd.robot import PandaKinematics

ARM_LABELS = tuple('ABCDEFGH')
GROUPS = ['self_A', 'self_B', 'self_C',
          'environment_A', 'environment_B', 'environment_C',
          'inter_AB', 'inter_AC', 'inter_BC']
PAIR_GROUPS = {'inter_AB': (0, 1), 'inter_AC': (0, 2), 'inter_BC': (1, 2)}
GROUP_PAIRS = {**{f'self_{name}': (i,) for i, name in enumerate(ARM_LABELS)},
               **{f'environment_{name}': (i,) for i, name in enumerate(ARM_LABELS)},
               **PAIR_GROUPS}


def scene_for_config(cfg):
    """Rigid tabletop, four real collision legs, and a floor with top z=-0.8."""
    spec = cfg['multi']
    scene = spec.get('scene', 'shared_crossing_table')
    if scene != 'shared_crossing_table':
        raise ValueError(f'Unsupported multi-arm scene: {scene}')
    size = np.asarray(spec.get('table_size', 2.4), dtype=float)
    if size.ndim == 0:
        size = np.array([float(size), float(size), .08])
    elif size.shape == (2,):
        size = np.r_[size, .08]
    if size.shape != (3,) or np.any(size <= 0) or size[2] >= .8:
        raise ValueError('table_size must be positive width/depth/(thickness), thickness < .8 m')
    center_xy = np.asarray(spec.get('table_center_xy', [0., 0.]), dtype=float)
    if center_xy.shape != (2,):
        raise ValueError('table_center_xy must have two coordinates')
    tabletop = dict(kind='box', center=[*center_xy, -size[2]/2],
                    size=size.tolist(), extra=False, role='mounting_table')
    leg_width = .10
    inset = .12
    if np.min(size[:2]) <= 2*inset + leg_width:
        raise ValueError('table is too small for four support legs')
    leg_height = .8-size[2]
    legs = [dict(kind='box', center=[center_xy[0]+sx*(size[0]/2-inset),
                                   center_xy[1]+sy*(size[1]/2-inset),
                                   -.8+leg_height/2],
                 size=[leg_width, leg_width, leg_height], extra=False, role='table_leg')
            for sx in (-1, 1) for sy in (-1, 1)]
    floor = dict(kind='box', center=[*center_xy, -.825],
                 size=[size[0]+.5, size[1]+.5, .05], extra=False, role='floor')
    extra = []
    for item in spec.get('extra_obstacles', []):
        obj = dict(item)
        if obj.get('kind') not in ('box', 'sphere'):
            raise ValueError('extra_obstacles support box and sphere shapes')
        obj.setdefault('extra', True)
        obj.setdefault('role', 'obstacle')
        if len(obj.get('center', [])) != 3:
            raise ValueError('Each obstacle requires a three-dimensional center')
        if obj['kind'] == 'sphere' and obj.get('radius', 0) <= 0:
            raise ValueError('Sphere obstacle radius must be positive')
        if obj['kind'] == 'box' and (np.shape(obj.get('size')) != (3,) or np.any(np.asarray(obj['size']) <= 0)):
            raise ValueError('Box obstacle size must contain three positive values')
        extra.append(obj)
    return [tabletop, *legs, floor, *extra]


from .payload_assets import build_assets, payload_specs


class MultiWorld:
    groups = GROUPS
    group_pairs = GROUP_PAIRS
    pair_groups = PAIR_GROUPS

    def __init__(self, cfg, connection_mode=p.DIRECT, client_id=None):
        self.cfg = cfg
        self.n_arms = len(cfg['multi']['base_transforms'])
        if not 1 <= self.n_arms <= len(ARM_LABELS):
            raise ValueError('Supported arm count is 1 through 8')
        labels = ARM_LABELS[:self.n_arms]
        self.pair_groups = {f'inter_{labels[i]}{labels[j]}': (i,j) for i in range(self.n_arms) for j in range(i+1,self.n_arms)}
        self.group_pairs = {**{f'self_{a}': (i,) for i,a in enumerate(labels)}, **{f'environment_{a}': (i,) for i,a in enumerate(labels)}, **self.pair_groups}
        self.groups = list(self.group_pairs)
        self.base = np.asarray(cfg['multi']['base_transforms'], dtype=float)
        if self.base.shape != (self.n_arms, 4, 4):
            raise ValueError('multi.base_transforms must have shape (self.n_arms, 4, 4)')
        if not np.allclose(self.base[:, 3], [0, 0, 0, 1]):
            raise ValueError('base_transforms must be homogeneous transforms')
        for T in self.base:
            if not np.allclose(T[:3, :3].T@T[:3, :3], np.eye(3), atol=1e-8) or not np.isclose(np.linalg.det(T[:3, :3]), 1.):
                raise ValueError('base rotations must belong to SO(3)')
        self.geometry = scene_for_config(cfg)
        self.scene = cfg['multi'].get('scene', 'shared_crossing_table')
        self.cutoff = float(cfg['multi'].get('distance_cutoff', .2))
        # A caller-owned connection allows switching live scenes in one window.
        self.owns_client = client_id is None
        self.client = p.connect(connection_mode) if client_id is None else client_id
        if self.client < 0 or not p.isConnected(self.client):
            raise RuntimeError('Could not connect to PyBullet')
        self.closed = False
        sim = cfg['simulation']
        p.setGravity(0, 0, -sim['gravity'], physicsClientId=self.client)
        p.setTimeStep(sim['dt'], physicsClientId=self.client)
        p.setPhysicsEngineParameter(numSolverIterations=sim['solver_iterations'],
                                   deterministicOverlappingPairs=1, physicsClientId=self.client)
        self.robots, self.body_to_arm = [], {}
        self.payloads = payload_specs(cfg)
        if len({s['enabled'] for s in self.payloads}) != 1:
            raise ValueError('Use either all loaded arms or all unloaded arms in this version')
        urdfs = [build_assets(ROOT, item) for item in self.payloads]
        urdf = urdfs[0]
        for i, T in enumerate(self.base):
            body = p.loadURDF(str(urdfs[i]), basePosition=T[:3, 3],
                              baseOrientation=Rotation.from_matrix(T[:3, :3]).as_quat(),
                              useFixedBase=True,
                              flags=p.URDF_USE_INERTIA_FROM_FILE | p.URDF_USE_SELF_COLLISION | p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT,
                              physicsClientId=self.client)
            self.robots.append(body)
            self.body_to_arm[body] = i
            p.setJointMotorControlArray(body, list(range(7)), p.VELOCITY_CONTROL,
                                       forces=[0]*7, physicsClientId=self.client)
            for j in range(p.getNumJoints(body, physicsClientId=self.client)):
                p.changeDynamics(body, j, linearDamping=0, angularDamping=0, physicsClientId=self.client)
        body = self.robots[0]
        self.links = {'panda_link0': -1}
        parents = {-1: None}
        for j in range(p.getNumJoints(body, physicsClientId=self.client)):
            item = p.getJointInfo(body, j, physicsClientId=self.client)
            self.links[item[12].decode()] = j
            parents[j] = item[16]
        self.names = {v: k for k, v in self.links.items()}
        self.payload_link = self.links.get('transport_payload')
        colors = [[0, .45, .7, 1], [.835, .369, 0, 1], [0, .62, .45, 1], [.50, .33, .65, 1], [.80, .47, .65, 1], [.34, .71, .91, 1], [.40,.40,.40,1], [.65,.52,.08,1]]
        for i, body in enumerate(self.robots):
            for link in (self.payload_link, self.links['panda_hand']):
                if link is None:
                    continue
                p.changeVisualShape(body, link, rgbaColor=colors[i], physicsClientId=self.client)
        self.obstacles = []
        for obj in self.geometry:
            args = dict(radius=obj['radius']) if obj['kind'] == 'sphere' else dict(halfExtents=(np.asarray(obj['size'])/2).tolist())
            kind = p.GEOM_SPHERE if obj['kind'] == 'sphere' else p.GEOM_BOX
            col = p.createCollisionShape(kind, physicsClientId=self.client, **args)
            color = [.82, .27, .22, 1] if obj['extra'] else [.64, .70, .76, 1]
            color = {'floor': [.89, .90, .91, 1],
                     'mounting_table': [.53, .57, .61, 1],
                     'table_leg': [.31, .34, .37, 1]}.get(obj.get('role'), color)
            vis = p.createVisualShape(kind, rgbaColor=color, physicsClientId=self.client, **args)
            self.obstacles.append(p.createMultiBody(baseMass=0, baseCollisionShapeIndex=col,
                                                   baseVisualShapeIndex=vis, basePosition=obj['center'],
                                                   physicsClientId=self.client))
        self.table = self.obstacles[0]

        def ancestors(j):
            a = {j: 0}
            while parents[j] is not None:
                a[parents[j]] = a[j]+1
                j = parents[j]
            return a

        ancestry = {j: ancestors(j) for j in parents}
        self.self_pairs, self.excluded = [], []
        fingers = {self.links['panda_leftfinger'], self.links['panda_rightfinger'], self.links['panda_hand']}
        for a in parents:
            for b in parents:
                if b <= a:
                    continue
                near = min(ancestry[a][k]+ancestry[b][k] for k in ancestry[a].keys() & ancestry[b].keys()) <= 2
                grasp = (a == self.payload_link and b in fingers) or (b == self.payload_link and a in fingers)
                if near or grasp:
                    self.excluded.append((a, b))
                    for body in self.robots:
                        p.setCollisionFilterPair(body, body, a, b, 0, physicsClientId=self.client)
                else:
                    self.self_pairs.append((a, b))
        # Fixed robot bases are bolted to the tabletop; only that intended
        # base-table contact is excluded, not arm links, legs, or the floor.
        for body in self.robots:
            p.setCollisionFilterPair(body, self.table, -1, -1, 0, physicsClientId=self.client)
        self.kin = PandaKinematics(urdf)

    def _groups(self, groups):
        if groups is None:
            return list(self.groups)
        if isinstance(groups, (str, int, np.integer)):
            groups = [groups]
        result = [self.groups[int(g)] if isinstance(g, (int, np.integer)) else g for g in groups]
        unknown = set(result)-set(self.groups)
        if unknown:
            raise ValueError(f'Unknown distance groups: {sorted(unknown)}')
        return result

    def groups_for_arm(self, arm):
        """Local self/environment constraints and all relevant inter-arm pairs."""
        return [group for group in self.groups if int(arm) in self.group_pairs[group]]

    def reset(self, q, dq=None):
        q = np.asarray(q)
        dq = np.zeros((self.n_arms, 7)) if dq is None else np.asarray(dq)
        if q.shape != (self.n_arms, 7) or dq.shape != (self.n_arms, 7):
            raise ValueError('q and dq must have shape (self.n_arms, 7)')
        for i, body in enumerate(self.robots):
            for j in range(7):
                p.resetJointState(body, j, float(q[i, j]), float(dq[i, j]), physicsClientId=self.client)
            for j in (9, 10):
                p.resetJointState(body, j, .04, physicsClientId=self.client)
            p.setJointMotorControlArray(body, [9, 10], p.POSITION_CONTROL,
                                       targetPositions=[.04, .04], forces=[20, 20], physicsClientId=self.client)

    def state(self):
        states = [p.getJointStates(b, list(range(7)), physicsClientId=self.client) for b in self.robots]
        return np.array([[s[0] for s in row] for row in states]), np.array([[s[1] for s in row] for row in states])

    def frames(self, q):
        """q: (..., n_arms, 7); URDF link frames include each actual mounting transform."""
        if q.shape[-2:] != (self.n_arms, 7):
            raise ValueError('q must end in shape (self.n_arms, 7)')
        local = self.kin.forward(q)
        base = torch.as_tensor(self.base, dtype=q.dtype, device=q.device)
        frames = {name: base@T for name, T in local.items()}
        # Exact arm-specific fixed payload transform; unchanged Panda chain.
        mount = torch.eye(4, dtype=q.dtype, device=q.device).repeat(self.n_arms, 1, 1)
        mount[:, :3, 3] = torch.as_tensor([x['tcp_offset_m'] for x in self.payloads], dtype=q.dtype, device=q.device)
        frames['transport_payload'] = frames['panda_grasptarget'] @ mount
        return frames

    def fk(self):
        values = [p.getLinkState(b, self.links['panda_grasptarget'], computeForwardKinematics=True,
                                 physicsClientId=self.client) for b in self.robots]
        return np.array([v[4] for v in values]), np.array([Rotation.from_quat(v[5]).as_matrix() for v in values])

    def contacts_by_group(self, cutoff=None, groups=None):
        cutoff = self.cutoff if cutoff is None else cutoff
        result = []
        for group in self._groups(groups):
            arms = self.group_pairs[group]
            if group.startswith('self_'):
                body = self.robots[arms[0]]
                rows = []
                for a, b in self.self_pairs:
                    rows.extend(p.getClosestPoints(body, body, cutoff, linkIndexA=a, linkIndexB=b,
                                                   physicsClientId=self.client))
            elif group.startswith('environment_'):
                body = self.robots[arms[0]]
                rows = []
                for obstacle in self.obstacles:
                    rows.extend(c for c in p.getClosestPoints(body, obstacle, cutoff, physicsClientId=self.client)
                                if not (obstacle == self.table and c[3] == -1))
            else:
                rows = p.getClosestPoints(self.robots[arms[0]], self.robots[arms[1]], cutoff,
                                           physicsClientId=self.client)
            result.append(min(rows, key=lambda c: c[8]) if rows else None)
        return result

    def clearance(self, q=None, groups=None, cutoff=None):
        if q is not None:
            self.reset(q)
        cutoff = self.cutoff if cutoff is None else cutoff
        return np.array([c[8] if c else cutoff for c in self.contacts_by_group(cutoff=cutoff, groups=groups)])

    def distance_gradient(self, q, groups=None):
        """Return distances [T,G] and closest-feature gradients [T,G,3,7].

        The minimum is piecewise differentiable. At a closest-feature switch,
        the active witness supplies a one-sided/subgradient, as in DualWorld.
        Values beyond the search cutoff are clipped and have zero derivative.
        """
        q = np.asarray(q, dtype=float)
        if q.ndim != 3 or q.shape[1:] != (self.n_arms, 7):
            raise ValueError('distance_gradient q must have shape (T, 3, 7)')
        groups = self._groups(groups)
        if not groups or len(q) == 0:
            return np.empty((len(q), len(groups))), np.zeros((len(q), len(groups), self.n_arms, 7))
        active = []
        for row in q:
            self.reset(row)
            active.append(self.contacts_by_group(groups=groups))
        distances = np.array([[c[8] if c else self.cutoff for c in rows] for rows in active])
        var = torch.tensor(q, dtype=torch.float64, requires_grad=True)
        frames = self.frames(var)
        detached = {name: T.detach().numpy() for name, T in frames.items()}
        gradients = []
        for group in range(len(groups)):
            gathered = {}
            for time_index, rows in enumerate(active):
                c = rows[group]
                if c is None:
                    continue
                for body, link, point, sign in ((c[1], c[3], c[5], 1.), (c[2], c[4], c[6], -1.)):
                    if body not in self.body_to_arm:
                        continue
                    arm = self.body_to_arm[body]
                    name = self.names[link]
                    T = detached[name][time_index, arm]
                    local = T[:3, :3].T@(np.asarray(point)-T[:3, 3])
                    gathered.setdefault((name, arm), []).append((time_index, local, sign*np.asarray(c[7])))
            value = var.sum()*0
            for (name, arm), rows in gathered.items():
                ids = [r[0] for r in rows]
                T = frames[name][ids, arm]
                local = torch.tensor(np.array([r[1] for r in rows]), dtype=torch.float64)
                normal = torch.tensor(np.array([r[2] for r in rows]), dtype=torch.float64)
                point = torch.einsum('nij,nj->ni', T[:, :3, :3], local)+T[:, :3, 3]
                value = value+(point*normal).sum()
            gradients.append(torch.autograd.grad(value, var, retain_graph=group<len(groups)-1)[0].detach().numpy())
        return distances, np.stack(gradients, axis=1)

    def inverse_dynamics(self, q, dq, ddq):
        """Rigid-body inverse dynamics includes each original URDF inertia/load."""
        return np.array([p.calculateInverseDynamics(body, np.r_[q[i], .04, .04].tolist(),
                                                    np.r_[dq[i], 0, 0].tolist(), np.r_[ddq[i], 0, 0].tolist(),
                                                    physicsClientId=self.client)[:7]
                         for i, body in enumerate(self.robots)])

    def step(self, tau):
        tau = np.asarray(tau)
        if tau.shape != (self.n_arms, 7):
            raise ValueError('tau must have shape (self.n_arms, 7)')
        for i, body in enumerate(self.robots):
            p.setJointMotorControlArray(body, list(range(7)), p.TORQUE_CONTROL,
                                       forces=tau[i].tolist(), physicsClientId=self.client)
        p.stepSimulation(physicsClientId=self.client)

    def penetrating_contacts(self):
        result = []
        contacts = p.getContactPoints(physicsClientId=self.client)
        if contacts is None:
            # A GUI server can transiently fail to return a contact command.
            # Never interpret an unavailable query as an empty contact set.
            p.performCollisionDetection(physicsClientId=self.client)
            contacts = p.getContactPoints(physicsClientId=self.client)
        if contacts is None:
            raise RuntimeError('PyBullet contact query unavailable')
        for c in contacts:
            if c[8] >= -1e-5:
                continue
            if c[1] == c[2] and tuple(sorted((c[3], c[4]))) in self.excluded:
                continue
            if c[1] in self.body_to_arm and c[2] == self.table and c[3] == -1:
                continue
            if c[2] in self.body_to_arm and c[1] == self.table and c[4] == -1:
                continue
            result.append(c)
        return result

    def support_audit(self):
        """Check each complete fixed-base collision AABB, not only its origin."""
        obj = self.geometry[0]
        center = np.asarray(obj['center'])
        half = np.asarray(obj['size'])/2
        lo, hi = center-half, center+half
        rows = []
        for label, body in zip(ARM_LABELS, self.robots):
            aabb_lo, aabb_hi = map(np.asarray, p.getAABB(body, -1, physicsClientId=self.client))
            margins = np.r_[aabb_lo[:2]-lo[:2], hi[:2]-aabb_hi[:2]]
            rows.append(dict(arm=label, base_aabb_min_m=aabb_lo.tolist(), base_aabb_max_m=aabb_hi.tolist(),
                             horizontal_margins_m=margins.tolist(), min_margin_m=float(margins.min()),
                             supported=bool(np.all(margins >= 0)), mounting_plane_z_m=float(self.base[len(rows), 2, 3])))
        return dict(table_aabb_min_m=lo.tolist(), table_aabb_max_m=hi.tolist(),
                    floor_top_z_m=-.8, arms=rows, all_supported=all(row['supported'] for row in rows),
                    minimum_support_margin_m=min(row['min_margin_m'] for row in rows),
                    collision_geometry='All tabletop, four legs, floor, and optional obstacles are collision-enabled.')

    def close(self):
        if not self.closed:
            if self.owns_client and p.isConnected(self.client):
                p.disconnect(self.client)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
