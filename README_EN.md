<div align="center">

# Multi-Panda Generative Motion Planning

**Language / 语言切换:** [**中文 (README.md)**](README.md) · **English**

</div>

---

This repository showcases the core source code and multi-arm planning results for generative motion planning of 7-DOF Franka Panda manipulators. The main codebase and visual assets live in [`code/`](code/) (renamed from `panda_core_code_and_effects_20261217`), supporting **1, 2, 3, 4, 5, 6, and 8 arms** (7-arm excluded). Pre-existing root notes and documents have been preserved under [`archive/`](archive/).

> **Note**: This repository serves as a **source-code & results showcase** containing the core planner implementation, unified scene configuration entry points, and 14 historical simulation/trajectory figures. Experiment datasets, pretrained weights, robot URDF/mesh assets, default demo scripts, and videos are not bundled; see [`code/README.md`](code/README.md) for detailed runtime requirements.

---

## Design Principles & Architecture

For multi-arm collision-free planning on a shared tabletop, purely centralized nonlinear optimization suffers from high-dimensional ($7N$-DOF) local minima and scaling bottlenecks, while pure learning-based samplers struggle to strictly guarantee URDF mesh clearances and torque limits. To balance global exploration with strict feasibility, [`code/`](code/) adopts a hybrid pipeline combining **single-arm generative priors, low-dimensional spline parameterization, distributed Gauss–Seidel SQP coordination, and dense physics/dynamics auditing**:

```text
Start / Goal Joint Angles (N×7) + World Obstacles
   │
   ├─► 1. Single-Arm Diffusion Priors (mpd/model.py, mpd/diffusion.py)
   │      Conditional 1D Temporal U-Net + DDIM generates diverse smooth control-point priors
   │
   ├─► 2. Clamped Quintic B-Spline Parameterization (mpd/spline.py)
   │      Fixes 3 start & 3 end control points for C² zero-vel/acc boundaries; optimizes interior points
   │
   ├─► 3. Distributed Gauss–Seidel Spline SQP (distributed_sqp.py)
   │      Sequential 7-DOF per-arm local solves + neighbor trajectory snapshots + adaptive phase refinement
   │
   ├─► 4. Native URDF Mesh Gradients & Physics Audit (simulation.py, planner.py)
   │      PyBullet closest-point witness normals + exact URDF Jacobians + inverse dynamics torque audit
   │
   └─► PlanResult (q, dq, ddq, tcp, controls, success)
          └─ (Optional Standalone Module) Online Local Velocity QP (online.py)
```

### 1. Clamped Quintic B-Spline Parameterization ([`code/core/panda_planner/mpd/spline.py`](code/core/panda_planner/mpd/spline.py))
- Trajectories are parameterized by quintic (`degree=5`) clamped B-spline control points instead of dense discrete joint waypoints.
- `Spline.augment()` duplicates and clamps the first three and last three control points to enforce start/goal positions and zero terminal velocity/acceleration, leaving only interior control points (`inner`) as decision variables while enabling analytic derivatives ($q, \dot{q}, \ddot{q}$) and linear derivative constraints.

### 2. Single-Arm Conditional Diffusion Priors ([`code/core/panda_planner/mpd/model.py`](code/core/panda_planner/mpd/model.py), [`diffusion.py`](code/core/panda_planner/mpd/diffusion.py))
- `ContextEncoder` embeds start joint angles ($q_{\text{start}} \in \mathbb{R}^7$) and goal TCP pose (position $\mathbb{R}^3$ + flattened rotation $\mathbb{R}^9$) to condition a 1D `TemporalUNet` via `FiLMResidualTemporalBlock` layers.
- Using a cosine noise schedule (`cosine_schedule`) and consistent `ddim_update()`, the sampler generates multiple candidate priors per arm (`samples=12` by default), ranked by terminal joint distance to `goal[i]` to avoid poor local-optimization initializations.

### 3. Distributed Gauss–Seidel Spline SQP with Adaptive Refinement ([`code/core/panda_planner/distributed_sqp.py`](code/core/panda_planner/distributed_sqp.py))
- Rather than solving a monolithic $7N$-DOF problem, `DistributedSplineSQP` alternates sequentially over arms: each `local_solve` optimizes only a single 7-DOF spline control block while treating neighboring arms' latest broadcast trajectories (`neighbor_versions`) as fixed obstacles.
- **Two-stage execution & monotone feasibility**: an initial `coupled=False` stage resolves self and environment collisions independently per arm before `coupled=True` sweeps activate `inter_*` arm-pair constraints in `priority` order. Once a globally feasible iterate is reached (`feasible_mode=True`), updates commit only if feasibility is preserved without increasing cost. After each solve, `refinement_rounds` audit dense `final_verification_points` and inject worst-violating phases back into optimization.

### 4. Native URDF Mesh Clearances & Analytic Witness Gradients ([`code/core/panda_planner/simulation.py`](code/core/panda_planner/simulation.py), [`refinement.py`](code/core/panda_planner/mpd/refinement.py))
- `MultiWorld` queries closest points directly on PyBullet's native URDF collision meshes (without coarse sphere-envelope approximations) across `self_*`, `environment_*`, and `inter_*` groups.
- `MultiWorld.distance_gradient()` differentiates active closest-point witnesses through the exact URDF forward-kinematics chain to form piecewise-smooth gradients $n^\top (J_A - J_B)$ mapped into analytical SLSQP constraint Jacobians.

### 5. Strict Feasibility Audit & Decoupled Online Velocity QP ([`code/core/panda_planner/planner.py`](code/core/panda_planner/planner.py), [`online.py`](code/core/panda_planner/online.py))
- **Offline acceptance audit**: Before returning `PlanResult`, `GenerativePlanner.plan()` verifies `world.inverse_dynamics()` across dense phases (`torque_ratio <= 1.0`) alongside all clearance margins; unverified attempts are never marked `success=True`.
- **Independent online velocity QP**: For dynamic obstacles, `OnlineAvoidance` runs an `osqp`-based velocity controller tracking the global spline using real-time closest-point normals and estimated obstacle velocity, adding **tangential lifting** to avoid local equilibrium deadlocks of purely normal repulsive fields.

---

## Repository Layout

```text
.
├── README.md                          # Bilingual showcase homepage (ZH / EN switchable)
├── README_EN.md                       # Standalone English README
├── code/                              # Core source code & effect figures (from panda_core_code_and_effects_20261217)
│   ├── README.md                      # Detailed code delivery notes & API reference
│   ├── README.txt                     # Original delivery memo
│   ├── arm_scene_configs.py           # 1/2/3/4/5/6/8-arm mounting layouts & make_planner entry
│   ├── core/panda_planner/            # Core modules: Diffusion, Spline SQP, Simulation, Dynamics & Online QP
│   └── effects/                       # Historical scene & spatial trajectory figures (1–8 arms)
└── archive/                           # Preserved original root notes and reference files
    ├── README_original.md             # Earlier Master research overview README
    ├── sources.md                     # Earlier simulation notes
    └── Topics/                        # Earlier DMD reference PDF and topic notes
```

---

## Quick Entry & Layout Rules

[`code/arm_scene_configs.py`](code/arm_scene_configs.py) exposes three entry points:

| Function | Purpose |
|---|---|
| `base_transforms(arms, ...)` | Returns `(N, 4, 4)` fixed mounting poses (metres / radians) |
| `configure_runtime(resources, ...)` | Sets `PANDA_PLANNER_RESOURCES` and prepends `code/core` to `sys.path` |
| `make_planner(arms, checkpoint=..., resources=..., ...)` | Instantiates `GenerativePlanner` for `planner.plan(start, goal, obstacles)` |

Supported arm counts and ring mounting rules (7-arm excluded):

| Arms | Mounting Rule |
|---|---|
| 1 | World origin |
| 2 | `(-0.55, 0, 0)` and `(0.55, 0, 0)`, facing inward |
| 3 | Radius `0.62 m`, evenly spaced on circle |
| 4 | Radius `0.61–0.73 m`, perturbed ring |
| 5 | Radius `0.78–0.84 m`, perturbed ring |
| 6 | Radius `0.82–0.88 m`, perturbed ring |
| 8 | Radius `0.92–0.98 m`, perturbed ring |

> **Dependencies**: Python 3.10+, NumPy, SciPy, PyTorch, PyBullet, Matplotlib, Pillow, PyYAML, and `threadpoolctl` (`mujoco` for the MuJoCo backend; `osqp` for online velocity QP). External `checkpoint` weights and a `resources` directory containing `default_config.json`, `robots/panda/panda.urdf`, and `assets/panda_sphere_config.yaml` must be provided by the caller.

---

## Showcase Gallery (1–8 Arms)

All figures below are historical representative cases from `code/effects/` illustrating tabletop mounting layouts and spatial end-effector trajectories (not re-simulated for this packaging; see [`code/README.md`](code/README.md)).

### 1-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![1-arm scene](code/effects/1arm/scene.png) | ![1-arm spatial trajectory](code/effects/1arm/spatial_trajectory.png) |

### 2-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![2-arm scene](code/effects/2arm/scene.png) | ![2-arm spatial trajectory](code/effects/2arm/spatial_trajectory.png) |

### 3-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![3-arm scene](code/effects/3arm/scene.png) | ![3-arm spatial trajectory](code/effects/3arm/spatial_trajectory.png) |

### 4-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![4-arm scene](code/effects/4arm/scene.png) | ![4-arm spatial trajectory](code/effects/4arm/spatial_trajectory.png) |

### 5-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![5-arm scene](code/effects/5arm/scene.png) | ![5-arm spatial trajectory](code/effects/5arm/spatial_trajectory.png) |

### 6-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![6-arm scene](code/effects/6arm/scene.png) | ![6-arm spatial trajectory](code/effects/6arm/spatial_trajectory.png) |

### 8-Arm
| Scene (`scene.png`) | Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![8-arm scene](code/effects/8arm/scene.png) | ![8-arm spatial trajectory](code/effects/8arm/spatial_trajectory.png) |
