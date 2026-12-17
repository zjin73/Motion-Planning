"""Measured-state, local velocity-QP avoidance for single/multiple Pandas.

The global generative spline is a reference, not the executed trajectory.
At every update a new QP uses native mesh distances, witness Jacobians and
measured obstacle velocity. This is local feedback optimization, not a learned
Reactive Flow network or a globally optimal nonlinear MPC solver.
"""
import time
import numpy as np
import pybullet as p
from scipy import sparse
from .mpd.robot import Q_MIN, Q_MAX, DQ_MAX, DDQ_MAX


class OnlineAvoidance:
    def __init__(self, world, moving_body, goal_direction, interval=.05):
        import osqp
        if world.n_arms != 1:
            raise ValueError('This online demo controller supports one arm')
        self.osqp = osqp
        self.world, self.body, self.moving = world, world.robots[0], moving_body
        self.dt = interval
        self.direction = np.asarray(goal_direction, dtype=float)
        self.direction /= np.linalg.norm(self.direction)
        self.previous = np.zeros(7)
        self.previous_obstacle = None
        self.durations = []

    def update(self, q_reference, dq_reference, tcp_reference):
        began = time.perf_counter()
        w = self.world
        q, dq = w.state()
        q, dq = q[0], dq[0]
        center = np.array(p.getBasePositionAndOrientation(self.moving, physicsClientId=w.client)[0])
        velocity = np.zeros(3) if self.previous_obstacle is None else (center-self.previous_obstacle)/self.dt
        self.previous_obstacle = center.copy()
        cache = {}

        def jacobian(link, point=None):
            if link == -1:
                return np.zeros((3, 7))
            if link not in cache:
                state = p.getLinkState(self.body, link, computeForwardKinematics=True, physicsClientId=w.client)
                jv, jw = p.calculateJacobian(self.body, link, [0., 0., 0.], np.r_[q, .04, .04].tolist(),
                                             [0.]*9, [0.]*9, physicsClientId=w.client)
                R = w.base[0, :3, :3]
                cache[link] = (np.asarray(state[4]), R@np.asarray(jv)[:, :7], R@np.asarray(jw)[:, :7])
            origin, jv, jw = cache[link]
            if point is None:
                return jv
            r = np.asarray(point)-origin
            cross = np.array([[0., -r[2], r[1]], [r[2], 0., -r[0]], [-r[1], r[0], 0.]])
            return jv-cross@jw

        tcp = w.fk()[0][0]
        J = jacobian(w.links['panda_grasptarget'])
        contacts = []
        moving_rows = []
        for obstacle in w.obstacles:
            rows = p.getClosestPoints(self.body, obstacle, .40, physicsClientId=w.client)
            if rows is None:
                raise RuntimeError('Online collision query failed')
            nearest = {}
            for row in rows:
                if obstacle == w.table and row[3] == -1:
                    continue
                key = row[3]
                if key not in nearest or row[8] < nearest[key][8]:
                    nearest[key] = row
            contacts.extend(nearest.values())
            if obstacle == self.moving:
                moving_rows = list(nearest.values())
        contacts += [row for row in w.contacts_by_group(groups='self_A') if row is not None]
        moving_gap = min((r[8] for r in moving_rows), default=.40)
        desired_cart = 1.5*(np.asarray(tcp_reference)-tcp)
        activation = 0.
        if moving_rows:
            closest = min(moving_rows, key=lambda r:r[8])
            normal = np.asarray(closest[7])
            predicted_gap = moving_gap-max(0., normal@velocity)*.8
            activation = float(np.clip((.26-predicted_gap)/.20, 0., 1.))
            passed = self.direction@(tcp-center)
            activation *= float(np.clip((.15-passed)/.10, 0., 1.))
            # Lift tangentially while maintaining forward task progress. This
            # avoids the stopping equilibrium of a purely normal repulsive field.
            up = np.array([0., 0., 1.])
            tangent = up-normal*(normal@up)
            tangent /= max(np.linalg.norm(tangent), .1)
            desired_cart += activation*(.22*tangent+.06*normal)
        desired_cart = np.clip(desired_cart, -.30, .30)
        posture = np.asarray(dq_reference)+.8*(np.asarray(q_reference)-q)
        H = 1.5*np.eye(7)+35.*J.T@J
        linear = -1.5*posture-35.*J.T@desired_cart
        rows = [np.eye(7)]
        lower = [np.maximum.reduce([-DQ_MAX, (Q_MIN+.01-q)/self.dt, self.previous-DDQ_MAX*self.dt])]
        upper = [np.minimum.reduce([DQ_MAX, (Q_MAX-.01-q)/self.dt, self.previous+DDQ_MAX*self.dt])]
        for contact in contacts:
            normal = np.asarray(contact[7])
            gradient = normal@jacobian(contact[3], contact[5])
            self_collision = contact[1] == contact[2]
            if self_collision:
                gradient -= normal@jacobian(contact[4], contact[6])
            margin = .012 if self_collision else (.050 if contact[2]==self.moving else .020)
            rhs = -4.*(contact[8]-margin)
            if contact[2] == self.moving:
                rhs += normal@velocity
            if np.linalg.norm(gradient)<1e-8 and rhs<=0:
                continue
            rows.append(gradient[None])
            lower.append(np.array([rhs]))
            upper.append(np.array([np.inf]))
        # No scripted reversal: constrain progress along the start-goal direction.
        rows.append((self.direction@J)[None])
        lower.append(np.array([-.0002]))
        upper.append(np.array([np.inf]))
        A = np.vstack(rows)
        lo, hi = np.concatenate(lower), np.concatenate(upper)
        solver = self.osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(H)), q=linear, A=sparse.csc_matrix(A),
                     l=lo, u=hi, verbose=False, eps_abs=1e-5, eps_rel=1e-5,
                     max_iter=4000, polishing=False)
        solver.warm_start(x=self.previous)
        solution = solver.solve(raise_error=False)
        if solution.info.status_val not in (1, 2) or solution.x is None:
            raise RuntimeError(f'Online avoidance QP failed: {solution.info.status}')
        command = solution.x.copy()
        violation = max(float(np.max(lo-A@command)), float(np.max(A@command-hi)))
        if not np.isfinite(command).all() or violation>5e-4:
            raise RuntimeError(f'Online avoidance constraint violation: {violation}')
        self.previous = command.copy()
        elapsed = time.perf_counter()-began
        self.durations.append(elapsed)
        return command, dict(seconds=elapsed, solver_seconds=solution.info.run_time, moving_gap=moving_gap, activation=activation,
                             constraint_violation=violation, solver_status=solution.info.status)


class NativeJacobians:
    """World-frame witness Jacobians for individually rotated Panda bases."""
    def __init__(self, world, q):
        self.world, self.q, self.cache = world, q, {}

    def __call__(self, arm, link, point=None):
        if link == -1:
            return np.zeros((3, 7))
        key = (arm, link)
        w = self.world
        if key not in self.cache:
            body = w.robots[arm]
            state = p.getLinkState(body, link, computeForwardKinematics=True, physicsClientId=w.client)
            jv, jw = p.calculateJacobian(body, link, [0.,0.,0.], np.r_[self.q[arm],.04,.04].tolist(),
                                         [0.]*9, [0.]*9, physicsClientId=w.client)
            R = w.base[arm,:3,:3]
            self.cache[key] = (np.asarray(state[4]), R@np.asarray(jv)[:,:7], R@np.asarray(jw)[:,:7])
        origin, jv, jw = self.cache[key]
        if point is None:
            return jv
        r = np.asarray(point)-origin
        cross = np.array([[0.,-r[2],r[1]],[r[2],0.,-r[0]],[-r[1],r[0],0.]])
        return jv-cross@jw


class MultiOnlineAvoidance:
    """Joint measured-state velocity QP with online priority yielding.

    Independent generative references do not encode neighbour avoidance.
    All pairwise mesh-witness constraints are rebuilt at each control tick.
    A deterministic right-of-way rule breaks symmetric head-on deadlock:
    the lower-priority arm slows and lifts tangentially while still advancing.
    This is centralized local feedback, not distributed nonlinear MPC.
    """
    def __init__(self, world, starts, goals, interval=.05):
        import osqp
        self.osqp, self.world, self.dt = osqp, world, interval
        self.n = world.n_arms
        if self.n < 2:
            raise ValueError('Use OnlineAvoidance for the single moving-obstacle scene')
        self.starts, self.goals = np.asarray(starts), np.asarray(goals)
        directions = self.goals-self.starts
        self.directions = directions/np.linalg.norm(directions,axis=1)[:,None]
        self.previous = np.zeros(7*self.n)
        self.inter_margin = .04 if self.n<=3 else .025

    def update(self, q_reference, dq_reference, tcp_reference):
        began = time.perf_counter()
        w, n = self.world, self.n
        q, dq = w.state()
        tcp = w.fk()[0]
        jac = NativeJacobians(w,q)
        J = [jac(i,w.links['panda_grasptarget']) for i in range(n)]
        posture = np.asarray(dq_reference)+.8*(np.asarray(q_reference)-q)
        contacts, pairs = [], []
        for i,body in enumerate(w.robots):
            for obstacle in w.obstacles:
                rows = p.getClosestPoints(body,obstacle,.32,physicsClientId=w.client)
                if rows is None:
                    raise RuntimeError('Online environment query unavailable')
                nearest = {}
                for row in rows:
                    if obstacle==w.table and row[3]==-1:
                        continue
                    if row[3] not in nearest or row[8]<nearest[row[3]][8]:
                        nearest[row[3]] = row
                contacts.extend(nearest.values())
            contacts.extend(row for row in w.contacts_by_group(groups=f'self_{chr(65+i)}') if row is not None)
            for j in range(i+1,n):
                rows = p.getClosestPoints(body,w.robots[j],.32,physicsClientId=w.client)
                if rows is None:
                    raise RuntimeError('Online inter-arm query unavailable')
                nearest = {}
                for row in rows:
                    key = (row[3],row[4])
                    if key not in nearest or row[8]<nearest[key][8]:
                        nearest[key] = row
                contacts.extend(nearest.values())
                if nearest:
                    pairs.append((i,j,list(nearest.values())))
        activation = np.zeros(n)
        lifts = np.zeros((n,3))
        pair_gap = .32
        for i,j,rows in pairs:
            pair_gap = min(pair_gap,min(row[8] for row in rows))
            # React to currently observed geometry and nominal relative closing
            # velocity, not a precomputed collision time or scripted detour.
            risk, normal = 0., None
            for row in rows:
                ni = np.asarray(row[7])
                closing = ni@(jac(i,row[3],row[5])@posture[i]-jac(j,row[4],row[6])@posture[j])
                predicted = row[8]+min(0.,closing)*.8
                value = float(np.clip((.15-predicted)/.12,0.,1.)*np.clip(-closing/.025,0.,1.))
                if value>risk:
                    risk,normal = value,ni
            if normal is None:
                continue
            # First arm yields: fixed priority is reproducible and independent
            # of simulation time. Near a valid goal, release the lift bias.
            yielding = i
            risk *= float(np.clip(np.linalg.norm(self.goals[yielding]-tcp[yielding])/.06,0.,1.))
            tangent = np.array([0.,0.,1.])-normal*normal[2]
            tangent /= max(np.linalg.norm(tangent),.2)
            if n>3:
                toward = self.goals[yielding]-tcp[yielding]
                toward /= max(np.linalg.norm(toward),.01)
                goal_tangent = toward-normal*(normal@toward)
                goal_tangent /= max(np.linalg.norm(goal_tangent),.2)
                lift_weight = float(np.clip((self.goals[yielding,2]+.20-tcp[yielding,2])/.12,0.,1.))
                tangent = lift_weight*tangent+(1.-lift_weight)*goal_tangent
                tangent /= max(np.linalg.norm(tangent),.2)
            if risk>activation[yielding]:
                activation[yielding] = risk
                lifts[yielding] = .20*risk*tangent
        H = np.zeros((7*n,7*n))
        linear = np.zeros(7*n)
        for i in range(n):
            speed = 1.-.65*activation[i]
            desired_cart = np.clip(1.5*(np.asarray(tcp_reference)[i]-tcp[i])*speed+lifts[i],-.28,.28)
            block = slice(7*i,7*i+7)
            H[block,block] = 1.5*np.eye(7)+35.*J[i].T@J[i]
            linear[block] = -1.5*speed*posture[i]-35.*J[i].T@desired_cart
        previous = self.previous.reshape(n,7)
        rows = [np.eye(7*n)]
        lower = [np.maximum.reduce([np.broadcast_to(-DQ_MAX,q.shape),(Q_MIN+.01-q)/self.dt,
                                     previous-DDQ_MAX*self.dt]).ravel()]
        upper = [np.minimum.reduce([np.broadcast_to(DQ_MAX,q.shape),(Q_MAX-.01-q)/self.dt,
                                     previous+DDQ_MAX*self.dt]).ravel()]
        for row in contacts:
            gradient = np.zeros(7*n)
            normal = np.asarray(row[7])
            for body,link,point,sign in ((row[1],row[3],row[5],1.),(row[2],row[4],row[6],-1.)):
                if body in w.body_to_arm:
                    arm = w.body_to_arm[body]
                    gradient[7*arm:7*arm+7] += sign*normal@jac(arm,link,point)
            self_contact = row[1]==row[2]
            inter = not self_contact and row[1] in w.body_to_arm and row[2] in w.body_to_arm
            margin = .012 if self_contact else (self.inter_margin if inter else .020)
            rhs = -4.*(row[8]-margin)
            if np.linalg.norm(gradient)<1e-8 and rhs<=0:
                continue
            rows.append(gradient[None]);lower.append(np.array([rhs]));upper.append(np.array([np.inf]))
        for i in range(n):
            gradient = np.zeros(7*n)
            gradient[7*i:7*i+7] = self.directions[i]@J[i]
            remaining = self.directions[i]@(self.goals[i]-tcp[i])
            forward_limit = max(0.,2.*(remaining-.5*self.dt*(gradient@self.previous)))
            rows.append(gradient[None]);lower.append(np.array([-.0002]));upper.append(np.array([forward_limit]))
        A,lo,hi = np.vstack(rows),np.concatenate(lower),np.concatenate(upper)
        solver = self.osqp.OSQP()
        solver.setup(P=sparse.csc_matrix(np.triu(H)),q=linear,A=sparse.csc_matrix(A),l=lo,u=hi,
                     verbose=False,eps_abs=1e-5,eps_rel=1e-5,max_iter=8000,polishing=False)
        solver.warm_start(x=self.previous)
        solution = solver.solve(raise_error=False)
        if solution.info.status_val not in (1,2) or solution.x is None:
            raise RuntimeError(f'Multi-arm online QP failed: {solution.info.status}')
        command = solution.x.copy()
        violation = max(float(np.max(lo-A@command)),float(np.max(A@command-hi)))
        if not np.isfinite(command).all() or violation>5e-4:
            raise RuntimeError(f'Multi-arm online constraint violation: {violation}')
        self.previous = command.copy()
        return command.reshape(n,7),dict(seconds=time.perf_counter()-began,solver_seconds=solution.info.run_time,
            activation=activation.tolist(),minimum_inter_arm_distance=pair_gap,
            constraint_violation=violation,solver_status=solution.info.status)
