# Multi-Panda Generative Motion Planning

本仓库用于集中展示面向 7 自由度 Franka Panda 机械臂的生成式协同轨迹规划核心源码与多臂实验效果图（核心代码与效果图位于 [`code/`](code/) 目录，覆盖 **1、2、3、4、5、6、8 臂** 场景，不包含 7 臂配置）。

> **说明**：本仓库定位为**核心代码与效果展示库**，仅提供核心算法实现、集中式布局入口以及历史场景效果图（共 14 张），不包含默认演示脚本、训练数据集、预训练权重、外部 URDF 网格资源或仿真视频；详细交付说明见 [`code/README.md`](code/README.md)。

---

## 设计原理与核心思路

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

### 1. 参数化压缩与边界满足：Clamped 五次 B 样条（`code/core/panda_planner/mpd/spline.py`）
- 轨迹不在高维离散时间点上直接优化，而是由五次（`degree=5`）Clamped B 样条控制点唯一决定。
- `Spline.augment()` 自动重复并固定首尾各 3 个控制点，使轨线在起点与终点处天然保持 $C^2$ 连续，并严格满足位置边界及零速度、零加速度终端条件。
- 规划器优化变量仅需包含内部自由控制点（`inner`），并通过解析 B 样条基函数矩阵 `Spline.evaluate()` 直接导出光滑的 $q(t)$、$\dot{q}(t)$、$\ddot{q}(t)$ 与线性速度/加速度不等式约束。

### 2. 全局多模态引导：条件 Diffusion 先验（`code/core/panda_planner/mpd/model.py`、`mpd/diffusion.py`）
- 纯数值优化在多障碍、多构型自由度空间中易受初值困死；系统引入条件扩散去噪网络 `MPDDenoiser` 为每条机械臂独立生成高质量初值。
- `ContextEncoder` 将起点关节角 $q_{\text{start}} \in \mathbb{R}^7$ 与目标末端位姿（位置 $\mathbb{R}^3$ + 旋转矩阵展平 $\mathbb{R}^9$）编码为条件向量，通过 `FiLMResidualTemporalBlock` 调制一维时序卷积 `TemporalUNet`。
- 采样阶段基于余弦噪声调度（`cosine_schedule`）与一致性 `ddim_update()` 快速生成多组候选轨迹（默认 `samples=12`），再按末端与目标关节角的误差排序依次尝试。

### 3. 解耦维度爆炸：分布式 Gauss–Seidel 样条 SQP（`code/core/panda_planner/distributed_sqp.py`）
- 系统不构造集中式的 $7N$ 关节联合规划变量，而是采用**串行确定性分布式 Gauss–Seidel 规划**（`DistributedSplineSQP`）：每次 `local_solve` 仅更新单个机械臂自身的 7 关节样条控制块，其余邻臂则以带版本号（`neighbor_versions`）的时间索引快照轨迹作为固定约束边界。
- **两阶段调度与单调可行保持**：
  1. **独立阶段（`coupled=False`）**：各臂先忽略臂间交互约束，各自完成样条投影与自碰撞/环境避碰优化，避免初始轨迹交叉导致的早期锁死；
  2. **协同轮次（`coupled=True`）**：按 `priority` 顺序依次激活 `inter_*` 臂间耦合约束进行多轮协调；一旦获得全局可行解（`feasible_mode=True`），后续局部更新仅在保持可行且不恶化目标代价的前提下才允许提交广播（`committed`）。
- **自适应碰撞相位加密**：每轮 SLSQP 求解后，在更密集的检验网格（`final_verification_points`）上审计间隙；若某些相位点存在安全裕度违约，便动态将该处最严重的相位点补充进优化约束集合并继续迭代，避免离散采样漏检碰撞。

### 4. 精细几何表达：原生 URDF 网格与解析特征梯度（`code/core/panda_planner/simulation.py`、`mpd/refinement.py`）
- 在多机共存的 `MultiWorld` 物理世界中，直接使用 PyBullet 对真实 URDF 碰撞网格（而非粗糙近似球体）执行最近点查询，分别管理 `self_*`、`environment_*` 与 `inter_*` 三类安全间隙裕度。
- `MultiWorld.distance_gradient()` 在最近点 witness 处沿着真实 URDF 运动学链解析求导，配合外法线构造片段平滑梯度 $n^\top (J_A - J_B)$，通过 B 样条基映射为 SLSQP 可直接利用的解析约束雅可比。

### 5. 可行性准入审计与在线局部避障解耦（`code/core/panda_planner/planner.py`、`online.py`）
- **严格离线审计**：`GenerativePlanner.plan()` 在返回结果前，会在密集相位点调用 `world.inverse_dynamics()` 校验名义关节力矩比（`torque_ratio <= 1.0`）以及全分组最小碰撞间隙，未通过检查的尝试绝不会被标记为 `success=True`。
- **独立在线速度 QP（`OnlineAvoidance`）**：面向动态障碍场景时，可将全局生成的样条作为参考轨迹，独立运行基于 `osqp` 的局部速度 QP。控制器根据实测关节状态、实时最近点法线与估计障碍速度构造控制约束，并结合**切向抬升引导（tangential lifting）**避免纯法向排斥场带来的局部停滞死锁。

---

## 目录结构

```text
.
├── README.md                          # 仓库总览、设计原理与多臂效果展示
└── code/
    ├── README.md                      # 核心源码交付说明与接口细节
    ├── README.txt                     # 原始整理说明
    ├── arm_scene_configs.py           # 1/2/3/4/5/6/8 臂布局规则与统一入口 make_planner
    ├── core/
    │   └── panda_planner/
    │       ├── planner.py             # GenerativePlanner：候选生成、协调调用与力学审计
    │       ├── distributed_sqp.py     # DistributedSplineSQP：分布式样条 SQP 与消息快照
    │       ├── online.py              # OnlineAvoidance：基于 OSQP 的独立在线局部速度避障
    │       ├── simulation.py          # MultiWorld：多臂 PyBullet 场景、间隙与特征梯度
    │       ├── execution.py           # 力矩跟踪与积分执行
    │       ├── training.py            # 数据准备、模型训练、微调与续训
    │       ├── types.py               # PlanResult、PlanningError 与障碍物定义
    │       ├── paths.py               # 外部资源与权重路径解析
    │       ├── visualization.py       # PNG/GIF 导出接口
    │       ├── backends/              # PyBullet / MuJoCo 可视化后端
    │       └── mpd/                   # TemporalUNet、DDIM、五次 B 样条、IK 与代价模块
    └── effects/
        ├── 1arm/                      # 单臂场景图与末端空间轨迹图
        ├── 2arm/                      # 双臂场景图与末端空间轨迹图
        ├── 3arm/                      # 三臂场景图与末端空间轨迹图
        ├── 4arm/                      # 四臂场景图与末端空间轨迹图
        ├── 5arm/                      # 五臂场景图与末端空间轨迹图
        ├── 6arm/                      # 六臂场景图与末端空间轨迹图
        └── 8arm/                      # 八臂场景图与末端空间轨迹图
```

---

## 快速入口与布局配置

[`code/arm_scene_configs.py`](code/arm_scene_configs.py) 提供了三个集中式入口函数：

| 函数 | 用途 |
|---|---|
| `base_transforms(arms, ...)` | 生成 `(N, 4, 4)` 固定机械臂基座安装变换矩阵（单位：m / rad） |
| `configure_runtime(resources, ...)` | 注册外部资源路径 `PANDA_PLANNER_RESOURCES` 并将 `code/core` 加入搜索路径 |
| `make_planner(arms, checkpoint=..., resources=..., ...)` | 创建 `GenerativePlanner` 实例，之后可直接调用 `planner.plan(start, goal, obstacles)` |

支持的机械臂数量与环形基座布局规则（不包含 7 臂）：

| 臂数 | 基座布置规则 |
|---|---|
| 1 | 世界原点 |
| 2 | `(-0.55, 0, 0)`、`(0.55, 0, 0)`，相向布置 |
| 3 | 半径 `0.62 m`，圆周三等分 |
| 4 | 半径 `0.61–0.73 m`，近似圆周四等分 |
| 5 | 半径 `0.78–0.84 m`，近似圆周五等分 |
| 6 | 半径 `0.82–0.88 m`，近似圆周六等分 |
| 8 | 半径 `0.92–0.98 m`，近似圆周八等分 |

> **运行依赖**：Python 3.10+、NumPy、SciPy、PyTorch、PyBullet、Matplotlib、Pillow、PyYAML、threadpoolctl（使用 MuJoCo 后端另需 `mujoco`，在线 QP 需 `osqp`）。调用 `make_planner` 时需显式传入外部 `checkpoint` 权重文件以及包含 `default_config.json`、`robots/panda/panda.urdf`、`assets/panda_sphere_config.yaml` 的 `resources` 目录。

---

## 效果展示（1–8 臂历史仿真案例）

以下图像均来自 `code/effects/` 中的历史代表性实验案例（用于展示场景布置与末端空间轨迹效果；并非本次整理重新仿真生成，详见 [`code/README.md`](code/README.md)）：

### 单臂（1-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![1-arm scene](code/effects/1arm/scene.png) | ![1-arm spatial trajectory](code/effects/1arm/spatial_trajectory.png) |

### 双臂（2-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![2-arm scene](code/effects/2arm/scene.png) | ![2-arm spatial trajectory](code/effects/2arm/spatial_trajectory.png) |

### 三臂（3-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![3-arm scene](code/effects/3arm/scene.png) | ![3-arm spatial trajectory](code/effects/3arm/spatial_trajectory.png) |

### 四臂（4-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![4-arm scene](code/effects/4arm/scene.png) | ![4-arm spatial trajectory](code/effects/4arm/spatial_trajectory.png) |

### 五臂（5-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![5-arm scene](code/effects/5arm/scene.png) | ![5-arm spatial trajectory](code/effects/5arm/spatial_trajectory.png) |

### 六臂（6-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![6-arm scene](code/effects/6arm/scene.png) | ![6-arm spatial trajectory](code/effects/6arm/spatial_trajectory.png) |

### 八臂（8-Arm）
| 仿真场景 (`scene.png`) | 末端空间轨迹 (`spatial_trajectory.png`) |
| :---: | :---: |
| ![8-arm scene](code/effects/8arm/scene.png) | ![8-arm spatial trajectory](code/effects/8arm/spatial_trajectory.png) |
