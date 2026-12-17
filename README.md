<div align="center">

# Multi-Panda Generative Motion Planning

**语言 / Language:** [**中文**](#zh) · [**English**](#en) · [**效果展示 / Gallery**](#gallery) &nbsp;|&nbsp; **Standalone Pages:** [**中文 (README.md)**](README.md) · [**English (README_EN.md)**](README_EN.md)

</div>

---

<a id="zh"></a>

## 中文文档 · [Switch to English ↗](#en)

本仓库用于展示面向 7 自由度 Franka Panda 机械臂的生成式协同轨迹规划核心源码与多臂实验效果图。核心代码与效果图统一整理于 [`code/`](code/) 目录（原交付包 `panda_core_code_and_effects_20261217`），覆盖 **1、2、3、4、5、6、8 臂** 场景（不包含 7 臂配置）；仓库早期根目录资料已完整归档保留至 [`archive/`](archive/)。

> **说明**：本仓库定位为**核心代码与效果展示库**，提供核心算法实现、集中式布局入口以及 14 张历史代表性仿真效果图，不包含默认演示脚本、训练数据集、预训练权重、外部 URDF 网格资源或仿真视频；详细交付说明见 [`code/README.md`](code/README.md)。

### 设计原理与核心思路

面对多台 7-DOF 机械臂在同一共享工作台上的避碰规划问题，单纯使用全局联合非线性规划容易陷入高维局部极小值与维度爆炸，而单纯依赖深度学习生成模型又难以严格满足 URDF 级精细碰撞间隙与关节动力学边界。因此，[`code/`](code/) 采用 **“单臂生成式先验 + 低维样条参数化 + 分布式协同 SQP 精修 + 严格动力学审计”** 的混合架构：

```text
起点/目标关节角 (N×7) + 世界坐标障碍物
   │
   ├─► 1. 单臂 Diffusion 先验采样 (mpd/model.py, mpd/diffusion.py)
   │      条件 1D Temporal U-Net + DDIM，为每条臂快速生成多组平滑候选控制点
   │
   ├─► 2. Clamped 五次 B 样条参数化 (mpd/spline.py)
   │      固定首尾 3 个控制点天然锁定起止位置及零速度/零加速度边界，只优化内部自由控制点
   │
   ├─► 3. 分布式 Gauss–Seidel 样条 SQP (distributed_sqp.py)
   │      逐臂串行求解局部 7 关节控制块 + 邻臂轨迹消息广播 + 密集相位自适应加密
   │
   ├─► 4. 原生 URDF 网格几何梯度与严格审计 (simulation.py, planner.py)
   │      PyBullet 最近点 witness 法线 + URDF 运动学解析雅可比 + 逆动力学力矩校验
   │
   └─► PlanResult (q, dq, ddq, tcp, controls, success)
          └─ (可选独立模块) 在线局部速度 QP 避障 (online.py)
```

1. **Clamped 五次 B 样条参数化（[`code/core/panda_planner/mpd/spline.py`](code/core/panda_planner/mpd/spline.py)）**
   - 不在离散采样时间点上直接优化，而是以五次（`degree=5`）Clamped B 样条控制点表示整条轨迹。
   - `Spline.augment()` 自动重复并固定首尾各 3 个控制点，使轨迹天然满足 $C^2$ 连续与起止位置/零速度/零加速度边界；规划器仅优化内部自由控制点（`inner`），并通过解析基矩阵直接导出 $q(t)$、$\dot{q}(t)$、$\ddot{q}(t)$ 及线性导数约束。
2. **单臂条件 Diffusion 先验生成（[`code/core/panda_planner/mpd/model.py`](code/core/panda_planner/mpd/model.py)、[`diffusion.py`](code/core/panda_planner/mpd/diffusion.py)）**
   - `ContextEncoder` 将起点关节角 $q_{\text{start}} \in \mathbb{R}^7$ 与目标末端位姿（位置 $\mathbb{R}^3$ + 旋转矩阵展平 $\mathbb{R}^9$）编码为条件特征，经 `FiLMResidualTemporalBlock` 调制一维时序 `TemporalUNet`。
   - 采样过程使用余弦调度（`cosine_schedule`）与一致性 `ddim_update()` 快速生成多组候选轨迹（默认 `samples=12`），按末端误差排序依次尝试，大幅降低局部优化陷入不可行极小值的风险。
3. **分布式 Gauss–Seidel 样条 SQP 与自适应加密（[`code/core/panda_planner/distributed_sqp.py`](code/core/panda_planner/distributed_sqp.py)）**
   - 避免构造高维耦合的 $7N$ 关节联合变量：`DistributedSplineSQP` 通过串行确定性逐臂优化每次只求解一条机械臂的 7 关节样条控制块，其余邻臂以带版本号（`neighbor_versions`）的快照轨迹作为环境约束。
   - 先执行忽略臂间耦合的独立阶段（`coupled=False`）完成单臂投影避障，再按 `priority` 开启协同轮次（`coupled=True`）；一旦找到全局可行解（`feasible_mode=True`），后续局部更新须保持可行且不增大目标代价才提交广播；并在每轮精修后针对密集检验网格（`final_verification_points`）上的违约相位动态加密采样。
4. **原生 URDF 网格碰撞与解析特征梯度（[`code/core/panda_planner/simulation.py`](code/core/panda_planner/simulation.py)、[`refinement.py`](code/core/panda_planner/mpd/refinement.py)）**
   - `MultiWorld` 直接基于 PyBullet 对原始 URDF 碰撞网格执行最近点查询，精细管理 `self_*`、`environment_*` 与 `inter_*` 三类安全间隙裕度。
   - `MultiWorld.distance_gradient()` 在活跃最近点 witness 处沿 URDF 运动学链解析求导并结合外法线构造 $n^\top (J_A - J_B)$，映射为 SLSQP 可用的解析约束雅可比。
5. **严格离线审计与独立在线速度 QP（[`code/core/panda_planner/planner.py`](code/core/panda_planner/planner.py)、[`online.py`](code/core/panda_planner/online.py)）**
   - **离线准入审计**：`GenerativePlanner.plan()` 在返回 `PlanResult` 前，于密集相位点调用 `world.inverse_dynamics()` 校验名义力矩比（`torque_ratio <= 1.0`）与全分组最小间隙；任何未通过检查的结果都不会被标为 `success=True`。
   - **独立在线速度 QP**：面对动态障碍时，`OnlineAvoidance` 以全局样条作为参考轨迹，基于 `osqp` 与实测最近点法线/障碍速度构造局部速度二次规划，并加入切向抬升引导以回避纯法向排斥场导致的停滞死锁。

### 仓库目录结构

```text
.
├── README.md                          # 中英双文展示首页（可切换跳转）
├── README_EN.md                       # 独立英文版说明页
├── code/                              # 核心源码与效果图主目录（原 panda_core_code_and_effects_20261217）
│   ├── README.md                      # 交付说明与接口细节
│   ├── README.txt                     # 原始整理备忘
│   ├── arm_scene_configs.py           # 1/2/3/4/5/6/8 臂布局规则与入口 make_planner
│   ├── core/panda_planner/            # Diffusion、样条 SQP、仿真、动力学与在线 QP 核心库
│   └── effects/                       # 1/2/3/4/5/6/8 臂历史仿真场景图与空间轨迹图
└── archive/                           # 原仓库根目录历史资料完整归档
    ├── README_original.md             # 早期研究规划 README 备份
    ├── sources.md                     # 早期仿真引擎资料记录
    └── Topics/                        # 早期 DMD 相关 PDF 与笔记文件
```

### 快速入口与运行依赖

[`code/arm_scene_configs.py`](code/arm_scene_configs.py) 提供统一入口：
- `base_transforms(arms, ...)`：生成 `(N, 4, 4)` 固定机械臂基座安装位姿（单位：m / rad）。
- `configure_runtime(resources, ...)`：配置 `PANDA_PLANNER_RESOURCES` 并将 `code/core` 加入 Python 搜索路径。
- `make_planner(arms, checkpoint=..., resources=..., ...)`：实例化 `GenerativePlanner`，调用 `planner.plan(start, goal, obstacles)` 规划轨迹。

> **运行依赖**：Python 3.10+、NumPy、SciPy、PyTorch、PyBullet、Matplotlib、Pillow、PyYAML、threadpoolctl（MuJoCo 后端另需 `mujoco`，在线 QP 需 `osqp`）。调用前需显式提供外部训练权重 `checkpoint` 及包含 `default_config.json`、`robots/panda/panda.urdf`、`assets/panda_sphere_config.yaml` 的 `resources` 目录。

[查看 1–8 臂效果展示 ↓](#gallery)

---

<a id="en"></a>

## English Documentation · [切换回中文 ↗](#zh)

This repository showcases the core source code and multi-arm planning results for generative motion planning of 7-DOF Franka Panda manipulators. The main codebase and visual assets live in [`code/`](code/) (renamed from `panda_core_code_and_effects_20261217`), supporting **1, 2, 3, 4, 5, 6, and 8 arms** (7-arm excluded). Pre-existing root notes and documents have been preserved under [`archive/`](archive/).

> **Note**: This repository serves as a **source-code & results showcase** containing the core planner implementation, unified scene configuration entry points, and 14 historical simulation/trajectory figures. Experiment datasets, pretrained weights, robot URDF/mesh assets, default demo scripts, and videos are not bundled; see [`code/README.md`](code/README.md) for detailed runtime requirements.

### Design Principles & Architecture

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

1. **Clamped Quintic B-Spline Parameterization ([`code/core/panda_planner/mpd/spline.py`](code/core/panda_planner/mpd/spline.py))**
   - Trajectories are parameterized by quintic (`degree=5`) clamped B-spline control points instead of dense discrete joint waypoints.
   - `Spline.augment()` duplicates and clamps the first three and last three control points to enforce start/goal positions and zero terminal velocity/acceleration, leaving only interior control points (`inner`) as decision variables while enabling analytic derivatives ($q, \dot{q}, \ddot{q}$) and linear derivative constraints.
2. **Single-Arm Conditional Diffusion Priors ([`code/core/panda_planner/mpd/model.py`](code/core/panda_planner/mpd/model.py), [`diffusion.py`](code/core/panda_planner/mpd/diffusion.py))**
   - `ContextEncoder` embeds start joint angles ($q_{\text{start}} \in \mathbb{R}^7$) and goal TCP pose (position $\mathbb{R}^3$ + flattened rotation $\mathbb{R}^9$) to condition a 1D `TemporalUNet` via `FiLMResidualTemporalBlock` layers.
   - Using a cosine noise schedule (`cosine_schedule`) and consistent `ddim_update()`, the sampler generates multiple candidate priors per arm (`samples=12` by default), ranked by terminal joint distance to `goal[i]` to avoid poor local-optimization initializations.
3. **Distributed Gauss–Seidel Spline SQP with Adaptive Refinement ([`code/core/panda_planner/distributed_sqp.py`](code/core/panda_planner/distributed_sqp.py))**
   - Rather than solving a monolithic $7N$-DOF problem, `DistributedSplineSQP` alternates sequentially over arms: each `local_solve` optimizes only a single 7-DOF spline control block while treating neighboring arms' latest broadcast trajectories (`neighbor_versions`) as fixed obstacles.
   - **Two-stage execution & monotone feasibility**: an initial `coupled=False` stage resolves self and environment collisions independently per arm before `coupled=True` sweeps activate `inter_*` arm-pair constraints in `priority` order. Once a globally feasible iterate is reached (`feasible_mode=True`), updates commit only if feasibility is preserved without increasing cost. After each solve, `refinement_rounds` audit dense `final_verification_points` and inject worst-violating phases back into optimization.
4. **Native URDF Mesh Clearances & Analytic Witness Gradients ([`code/core/panda_planner/simulation.py`](code/core/panda_planner/simulation.py), [`refinement.py`](code/core/panda_planner/mpd/refinement.py))**
   - `MultiWorld` queries closest points directly on PyBullet's native URDF collision meshes (without coarse sphere-envelope approximations) across `self_*`, `environment_*`, and `inter_*` groups.
   - `MultiWorld.distance_gradient()` differentiates active closest-point witnesses through the exact URDF forward-kinematics chain to form piecewise-smooth gradients $n^\top (J_A - J_B)$ mapped into analytical SLSQP constraint Jacobians.
5. **Strict Feasibility Audit & Decoupled Online Velocity QP ([`code/core/panda_planner/planner.py`](code/core/panda_planner/planner.py), [`online.py`](code/core/panda_planner/online.py))**
   - **Offline acceptance audit**: Before returning `PlanResult`, `GenerativePlanner.plan()` verifies `world.inverse_dynamics()` across dense phases (`torque_ratio <= 1.0`) alongside all clearance margins; unverified attempts are never marked `success=True`.
   - **Independent online velocity QP**: For dynamic obstacles, `OnlineAvoidance` runs an `osqp`-based velocity controller tracking the global spline using real-time closest-point normals and estimated obstacle velocity, adding **tangential lifting** to avoid local equilibrium deadlocks of purely normal repulsive fields.

### Repository Layout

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

### Quick Entry & Requirements

[`code/arm_scene_configs.py`](code/arm_scene_configs.py) exposes three entry points:
- `base_transforms(arms, ...)` — returns `(N, 4, 4)` fixed base mounting transforms (metres / radians).
- `configure_runtime(resources, ...)` — configures `PANDA_PLANNER_RESOURCES` and prepends `code/core` to `sys.path`.
- `make_planner(arms, checkpoint=..., resources=..., ...)` — constructs `GenerativePlanner` for `planner.plan(start, goal, obstacles)`.

> **Dependencies**: Python 3.10+, NumPy, SciPy, PyTorch, PyBullet, Matplotlib, Pillow, PyYAML, and `threadpoolctl` (`mujoco` for the MuJoCo backend; `osqp` for online velocity QP). External `checkpoint` weights and a `resources` directory containing `default_config.json`, `robots/panda/panda.urdf`, and `assets/panda_sphere_config.yaml` must be provided by the caller.

---

<a id="gallery"></a>

## 效果展示 / Showcase Gallery (1–8 Arms)

以下图像来自 `code/effects/` 中的历史代表性实验案例（用于展示场景布置与末端空间轨迹效果；并非本次整理重新仿真生成，详见 [`code/README.md`](code/README.md)）。  
All figures below are historical representative cases from `code/effects/` illustrating tabletop mounting layouts and spatial end-effector trajectories (not re-simulated for this packaging; see [`code/README.md`](code/README.md)).

### 单臂 / 1-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![1-arm scene](code/effects/1arm/scene.png) | ![1-arm spatial trajectory](code/effects/1arm/spatial_trajectory.png) |

### 双臂 / 2-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![2-arm scene](code/effects/2arm/scene.png) | ![2-arm spatial trajectory](code/effects/2arm/spatial_trajectory.png) |

### 三臂 / 3-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![3-arm scene](code/effects/3arm/scene.png) | ![3-arm spatial trajectory](code/effects/3arm/spatial_trajectory.png) |

### 四臂 / 4-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![4-arm scene](code/effects/4arm/scene.png) | ![4-arm spatial trajectory](code/effects/4arm/spatial_trajectory.png) |

### 五臂 / 5-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![5-arm scene](code/effects/5arm/scene.png) | ![5-arm spatial trajectory](code/effects/5arm/spatial_trajectory.png) |

### 六臂 / 6-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![6-arm scene](code/effects/6arm/scene.png) | ![6-arm spatial trajectory](code/effects/6arm/spatial_trajectory.png) |

### 八臂 / 8-Arm
| 仿真场景 / Scene (`scene.png`) | 末端空间轨迹 / Spatial Trajectory (`spatial_trajectory.png`) |
| :---: | :---: |
| ![8-arm scene](code/effects/8arm/scene.png) | ![8-arm spatial trajectory](code/effects/8arm/spatial_trajectory.png) |

<div align="center">

[回到顶部 / Back to Top](#multi-panda-generative-motion-planning) · [**中文**](#zh) · [**English**](#en)

</div>
