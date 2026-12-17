"""Local spline SQP with explicit time-indexed neighbor-trajectory messages.

This is a serial deterministic simulation of distributed Gauss-Seidel planning:
each solve owns one seven-joint control block, never a central 7N-joint variable.
"""
from pathlib import Path
import time
import numpy as np
import torch
from scipy.optimize import minimize
from .mpd.refinement import SplineSQP
from .mpd.robot import Q_MIN, Q_MAX
from .io import save


class DistributedSplineSQP:
    def __init__(self, world, spline, prior, start, goal, cfg, folder):
        self.world, self.spline, self.cfg = world, spline, cfg
        self.options = cfg['multi']
        if sorted(self.options.get('priority', list(range(world.n_arms)))) != list(range(world.n_arms)):
            raise ValueError('SQP priority must be a permutation of all arm indices')
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.parts = [SplineSQP(world, spline, prior[i], start[i], goal[i], cfg['workflow']) for i in range(self.world.n_arms)]
        self.margins = np.r_[np.full(2 * self.world.n_arms, self.options['self_environment_margin']),
                             np.full(len(self.world.pair_groups), self.options['inter_arm_margin'])]
        self.full = np.stack([p.full(np.clip(prior[i, p.inner], Q_MIN, Q_MAX).ravel()) for i, p in enumerate(self.parts)])
        self.controls, self.trace, self.messages, self.blocks = [], [], [], []
        self.started = time.perf_counter()
        self.versions = np.zeros(self.world.n_arms, dtype=int)
        self.collision_phases = {}

    def terms(self, full):
        terms = np.empty((self.world.n_arms, 3))
        for arm, part in enumerate(self.parts):
            for order, (M, scale, weight) in enumerate(zip(part.matrices, part.scales, part.weights)):
                error = M @ full[arm] - (part.reference if order == 0 else 0.)
                terms[arm, order] = .5 * weight * np.sum(error**2 / scale**2 * part.integration[:, None])
        return terms

    def record(self, full, stage, arm=-1, sweep=-1, refinement=-1, iteration=0, local_gap=None):
        terms = self.terms(full)
        self.controls.append(full.copy())
        self.trace.append(dict(index=len(self.trace), stage=stage, active_arm=int(arm), sweep=int(sweep),
            refinement=int(refinement), iteration=int(iteration), seconds=time.perf_counter() - self.started,
            objective=terms.sum(axis=1).tolist(), objective_terms=terms.tolist(),
            neighbor_versions=self.versions.tolist(),
            local_minimum_clearance=None if local_gap is None else local_gap.min(axis=0).tolist()))
        if len(self.trace) % 25 == 0 or stage in ('initial', 'broadcast', 'final', 'independent_end'):
            self.checkpoint()

    def checkpoint(self):
        np.savez_compressed(self.folder / 'optimizer_checkpoint.npz', full=np.asarray(self.controls))
        save(self.folder / 'trace.json', self.trace)
        save(self.folder / 'messages.json', self.messages)
        save(self.folder / 'local_solves.json', self.blocks)

    def groups(self, arm, coupled):
        names = self.world.groups_for_arm(arm)
        if not coupled:
            names = [g for g in names if not g.startswith('inter_')]
        return np.array([self.world.groups.index(g) for g in names], dtype=int)

    def audit(self, full, phases=None):
        phases = np.linspace(0, 1, self.options['final_verification_points']) if phases is None else phases
        q = self.spline.evaluate(full, phases)[0].swapaxes(0, 1)
        gaps = np.array([self.world.clearance(row) for row in q])
        return phases, gaps

    def derivative_violation(self, part, x):
        return max(float(max(np.maximum(c.lb - c.A @ x, 0).max(),
                             np.maximum(c.A @ x - c.ub, 0).max())) for c in part.constraints)

    def local_solve(self, arm, coupled, sweep, project=False):
        before = time.perf_counter()
        part = self.parts[arm]
        snapshot = self.full.copy()
        own_groups = self.groups(arm, coupled)
        margins = self.margins[own_groups]
        x = snapshot[arm, part.inner].ravel()
        def assembled(z):
            full = snapshot.copy()
            full[arm] = part.full(z)
            return full
        if project:
            iteration = 0
            def projection_callback(z):
                nonlocal iteration
                iteration += 1
                self.record(assembled(z), 'local_projection', arm, sweep, iteration=iteration)
            fit = minimize(part.objective, x, jac=True, method='SLSQP', bounds=part.bounds,
                           constraints=part.constraints, callback=projection_callback,
                           options=dict(maxiter=150, ftol=1e-9))
            x = fit.x
        phases = self.collision_phases.get(arm, np.linspace(0, 1, self.options['initial_collision_points'])) if coupled else np.linspace(0, 1, self.options['initial_collision_points'])
        audit_phase = np.linspace(0, 1, self.options['final_verification_points'])
        initial_q = self.spline.evaluate(assembled(x), audit_phase)[0].swapaxes(0, 1)
        initial_gap = np.array([self.world.clearance(row, groups=own_groups) for row in initial_q])
        initial_violation = float(np.maximum(margins-initial_gap, 0).max())
        best_x = x.copy()
        best_key = (self.derivative_violation(part, x) > 1e-6, initial_violation, part.objective(x)[0])
        statuses = []
        accepted = False
        for refinement in range(self.options['refinement_rounds']):
            B = self.spline.basis(phases)
            neighbor_q = np.einsum('tn,rnj->trj', B, snapshot)
            cache = {}
            def collision(z):
                key = z.tobytes()
                if key not in cache:
                    q = neighbor_q.copy()
                    q[:, arm] = B @ part.full(z)
                    gaps, gradient = self.world.distance_gradient(q, groups=own_groups)
                    jac = (B[:, None, part.inner, None] * gradient[:, :, arm, None, :]).reshape(len(phases) * len(own_groups), -1)
                    cache.clear()
                    cache[key] = gaps, jac
                return cache[key]
            iteration = 0
            def callback(z):
                nonlocal iteration
                iteration += 1
                gaps, _ = collision(z)
                self.record(assembled(z), 'coordination' if coupled else 'independent',
                            arm, sweep, refinement, iteration, gaps)
            fit = minimize(part.objective, x, jac=True, method='SLSQP', bounds=part.bounds,
                constraints=[*part.constraints, dict(type='ineq',
                    fun=lambda z: (collision(z)[0] - margins).ravel(), jac=lambda z: collision(z)[1])],
                callback=callback, options=dict(maxiter=self.options['max_iterations'], ftol=1e-8))
            x = fit.x
            dense = np.unique(np.r_[np.linspace(0, 1, self.options['final_verification_points']), phases])
            q = self.spline.evaluate(assembled(x), dense)[0].swapaxes(0, 1)
            gaps = np.array([self.world.clearance(row, groups=own_groups) for row in q])
            violation = np.maximum(margins - gaps, 0).max(axis=1)
            derivative = self.derivative_violation(part, x)
            accepted = bool(violation.max() <= self.options['constraint_tolerance'] and derivative <= 1e-6)
            status = dict(refinement=refinement, solver_success=bool(fit.success), message=str(fit.message),
                iterations=int(fit.nit), constraint_points=len(phases), verification_points=len(dense),
                minimum_clearance=gaps.min(axis=0).tolist(), max_violation=float(violation.max()),
                derivative_violation=derivative, accepted=accepted)
            statuses.append(status)
            key = (derivative > 1e-6, float(violation.max()), part.objective(x)[0])
            if key < best_key:
                best_x, best_key = x.copy(), key
            print('local', arm+1, 'coupled', coupled, 'sweep', sweep, status, flush=True)
            if accepted:
                break
            ids = np.flatnonzero(violation > self.options['constraint_tolerance'])
            if not len(ids):
                break
            ids = ids[np.argsort(violation[ids])[-20:]]
            previous_count = len(phases)
            phases = np.unique(np.r_[phases, dense[ids]])
            if derivative > 1e-6:
                x = best_x.copy()
            if len(phases) == previous_count and not fit.success:
                break
        if not accepted:
            x = best_x.copy()
        if coupled:
            self.collision_phases[arm] = phases
        candidate = assembled(x)
        previous_cost = part.objective(snapshot[arm, part.inner].ravel())[0]
        candidate_cost = part.objective(x)[0]
        # Once a global feasible iterate has been established, a local message
        # must preserve feasibility and not increase the shared separable cost.
        committed = (self.derivative_violation(part, x) <= 1e-6 and
                     ((not getattr(self, 'feasible_mode', False) and (accepted or best_key[1] <= initial_violation + 1e-7))
                      or (accepted and candidate_cost <= previous_cost + 1e-8)))
        if committed:
            self.full = candidate
            self.versions[arm] += 1
        record = dict(arm=arm, coupled=coupled, sweep=sweep, accepted=accepted, committed=committed,
            own_decision_variables=len(x), neighbor_versions_read=self.versions.tolist(),
            previous_cost=previous_cost, returned_cost=candidate_cost, seconds=time.perf_counter() - before,
            constraint_groups=[self.world.groups[i] for i in own_groups], statuses=statuses)
        self.blocks.append(record)
        self.messages.append(dict(message=len(self.messages), sender=arm, recipients=[i for i in range(self.world.n_arms) if i != arm],
            version=int(self.versions[arm]), committed=committed, spline_count=self.spline.count,
            duration=self.spline.duration, endpoint_conditions='zero velocity and acceleration',
            full_state_index=len(self.controls), payload_bytes=int(self.full[arm].nbytes)))
        self.record(self.full, 'broadcast', arm, sweep)
        return record

    def solve(self):
        self.record(self.full, 'initial')
        for arm in range(self.world.n_arms):
            self.local_solve(arm, coupled=False, sweep=-1, project=True)
        independent = self.full.copy()
        self.record(self.full, 'independent_end')
        independent_phase, independent_gaps = self.audit(independent)
        np.savez_compressed(self.folder / 'independent_controls.npz', full=independent,
                            phase=independent_phase, clearance=independent_gaps)
        sweeps = []
        accepted = False
        self.feasible_mode = False
        for sweep in range(self.options['max_sweeps']):
            previous = self.terms(self.full).sum()
            for arm in self.options.get('priority', list(range(self.world.n_arms))):
                self.local_solve(arm, coupled=True, sweep=sweep)
            phase, gaps = self.audit(self.full)
            violation = float(np.maximum(self.margins - gaps, 0).max())
            derivative = max(self.derivative_violation(p, self.full[i, p.inner].ravel()) for i, p in enumerate(self.parts))
            accepted = bool(violation <= self.options['constraint_tolerance'] and derivative <= 1e-6)
            objective = float(self.terms(self.full).sum())
            sweeps.append(dict(sweep=sweep, accepted=accepted, objective=objective, max_violation=violation,
                               minimum_clearance=gaps.min(axis=0).tolist(), derivative_violation=derivative))
            print('SWEEP', sweeps[-1], flush=True)
            save(self.folder / 'sweeps.json', sweeps)
            if accepted and self.feasible_mode and abs(previous - objective) <= max(1e-6, .002 * previous):
                break
            self.feasible_mode = accepted
        self.record(self.full, 'final', sweep=sweep)
        self.checkpoint()
        return dict(full=self.full.copy(), independent=independent, phase=phase, gaps=gaps,
                    independent_phase=independent_phase, independent_gaps=independent_gaps,
                    accepted=accepted, sweeps=sweeps, seconds=time.perf_counter() - self.started,
                    objective_by_arm=self.terms(self.full).sum(axis=1).tolist())

    def export_history(self):
        total = len(self.trace)
        selected = set(np.linspace(0, total - 1, min(80, total), dtype=int).tolist())
        selected.update(i for i, row in enumerate(self.trace) if row['stage'] in ('initial', 'independent_end', 'broadcast', 'final'))
        selected = np.array(sorted(selected))
        full = np.asarray(self.controls)[selected]
        phase = np.linspace(0, 1, self.options['optimization_record_points'])
        trajectories, violations = [], []
        for k, controls in enumerate(full):
            q = self.spline.evaluate(controls, phase)[0].swapaxes(0, 1)
            with torch.no_grad():
                xyz = self.world.frames(torch.tensor(q, dtype=torch.float64))['panda_grasptarget'][..., :3, 3].numpy()
            trajectories.append(xyz)
            gaps = np.array([self.world.clearance(row) for row in q])
            violations.append(float(np.maximum(self.margins - gaps, 0).max()))
        terms = np.asarray([self.trace[k]['objective_terms'] for k in selected])
        np.savez_compressed(self.folder / 'optimization_history.npz', full=full, phase=phase,
            record_indices=selected, objective_terms=terms, objective=terms.sum(axis=-1),
            violation=np.array(violations), tcp_xyz=np.array(trajectories),
            active_arm=np.array([self.trace[k]['active_arm'] for k in selected]),
            sweep=np.array([self.trace[k]['sweep'] for k in selected]))
        save(self.folder / 'history_provenance.json', dict(complete_records=total, selected_records=len(selected),
            record_indices=selected.tolist(), geometric_diagnostic_points=len(phase),
            violation_unit='m', violation_definition='max over all display samples and all collision groups of max(required_margin - native_distance, 0)',
            meaning='Actual local-SQP iterates and broadcast states, exact B-spline evaluation and URDF FK; no interpolated optimization frames.',
            diagnostic_note='Violation in this history uses 97 display samples; final acceptance uses a denser independent audit.',
            x_axis='Original complete trace record index, not elapsed motion time.'))
