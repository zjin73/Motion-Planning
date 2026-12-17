# Multi-Panda Generative Motion Planning

面向 7 自由度 Panda 机械臂的生成式轨迹规划源码整理，支持 **1、2、3、4、5、6、8 臂**。七臂不包含在本交付中。

本目录提供核心实现、集中式场景配置入口以及历史场景效果图，不包含默认演示脚本、具体实验数据、训练样本、预训练权重或视频。

## 文件结构

```text
.
├── README.md                  # 文件结构、接口和效果图
├── README.txt                 # 本机交付说明
├── arm_scene_configs.py       # 各臂数布局配置及核心库调用入口
├── core/
│   └── panda_planner/
│       ├── planner.py         # 候选生成、约束优化及结果检查
│       ├── distributed_sqp.py # 多臂样条 SQP
│       ├── online.py          # 在线局部速度 QP 实现
│       ├── simulation.py      # PyBullet 碰撞与动力学接口
│       ├── execution.py       # 力矩跟踪和积分执行
│       ├── training.py        # 数据准备、训练、微调、续训
│       ├── types.py           # 障碍类型和轨迹结果
│       ├── paths.py           # 外部资源、权重路径
│       ├── visualization.py   # PNG/GIF 导出接口
│       ├── backends/          # PyBullet / MuJoCo 后端
│       └── mpd/               # 网络、扩散、样条、运动学和代价
└── effects/
    ├── 1arm/
    ├── 2arm/
    ├── 3arm/
    ├── 4arm/
    ├── 5arm/
    ├── 6arm/
    └── 8arm/
        ├── scene.png              # 仿真场景效果
        └── spatial_trajectory.png # 末端空间轨迹
```

每个臂数目录都包含上述两张图片，共 14 张。

## 方法和接口

核心流程为：**单臂 Diffusion 先验生成候选 → 多臂分布式样条 SQP → 原生几何与名义力矩检查 → 返回轨迹**。`online.py` 是独立的在线速度 QP 模块，不会因调用一次 `plan()` 自动启动。这里的核心流程不是旧版 Full / APF–Flow–Smooth 算法。

`arm_scene_configs.py` 提供三个入口：

| 函数 | 用途 |
|---|---|
| `base_transforms(arms, ...)` | 返回 `(N,4,4)` 基座安装变换 |
| `configure_runtime(resources, ...)` | 设置外部资源位置并加载本目录核心代码 |
| `make_planner(arms, checkpoint=..., resources=..., ...)` | 创建规划器，供调用者传入起终点和障碍 |

输入 `start`、`goal` 为 `(N,7)` 关节角，单位 rad；单臂也接受 `(7,)`。障碍位置采用世界坐标，单位 m。`planner.plan(start, goal, obstacles)` 返回 `PlanResult`，包含 `success`、`time`、`q`、`dq`、`ddq`、`tcp` 和检查报告。未通过检查的轨迹不能当作可执行结果。

## 布局规则

| 臂数 | 基座布置 |
|---|---|
| 1 | 世界原点 |
| 2 | `(-0.55,0,0)`、`(0.55,0,0)`，相向布置 |
| 3 | 半径 0.62 m，圆周三等分 |
| 4 | 半径 0.61–0.73 m，近似圆周四等分 |
| 5 | 半径 0.78–0.84 m，近似圆周五等分 |
| 6 | 半径 0.82–0.88 m，近似圆周六等分 |
| 8 | 半径 0.92–0.98 m，近似圆周八等分 |

`randomized=False` 使用半径范围中点和等角间距；`exact_inward=True` 使各机械臂严格朝向圆心。默认随机布局保留历史设置的小幅朝向变化。布局生成本身不保证任意起终点可达，规划时另行检查。

## 运行依赖与资源

这是源码交付，不是包含模型资源的独立安装包。需要 Python 3.10+、NumPy、SciPy、PyTorch、PyBullet、Matplotlib、Pillow、PyYAML 和 threadpoolctl。MuJoCo 后端另需 `mujoco`，在线 QP 另需 `osqp`。

调用 `make_planner` 时显式提供：

- `checkpoint`：已有的兼容训练权重文件。
- `resources`：已有资源目录，至少含 `default_config.json`、`robots/panda/panda.urdf` 及配套网格、`assets/panda_sphere_config.yaml`。

直接导入 `core/panda_planner` 前，应设置 `PANDA_PLANNER_RESOURCES` 并把 `core` 加入 Python 搜索路径。使用 `make_planner` 会处理这两步。重新训练还需要自行提供训练数据。仅下载本目录，尚不能在缺失上述资源的情况下执行规划。

## 场景效果

以下图片来自已保存的历史实验，每个臂数选择一个案例。没有为本次整理重新仿真。图片不代表任意随机种子生成的布局，也不是本源码包的新成功率测试。

### 单臂

![Single-arm scene](effects/1arm/scene.png)
![Single-arm spatial trajectory](effects/1arm/spatial_trajectory.png)

### 双臂

![Dual-arm scene](effects/2arm/scene.png)
![Dual-arm spatial trajectories](effects/2arm/spatial_trajectory.png)

### 三臂

![Three-arm scene](effects/3arm/scene.png)
![Three-arm spatial trajectories](effects/3arm/spatial_trajectory.png)

### 四臂

![Four-arm scene](effects/4arm/scene.png)
![Four-arm spatial trajectories](effects/4arm/spatial_trajectory.png)

### 五臂

![Five-arm scene](effects/5arm/scene.png)
![Five-arm spatial trajectories](effects/5arm/spatial_trajectory.png)

### 六臂

![Six-arm scene](effects/6arm/scene.png)
![Six-arm spatial trajectories](effects/6arm/spatial_trajectory.png)

### 八臂

![Eight-arm scene](effects/8arm/scene.png)
![Eight-arm spatial trajectories](effects/8arm/spatial_trajectory.png)

## 来源与验证

核心实现整理自 `panda_generative_planner`；配置规则及图片来自历史目录 `mpd_panda_all_arms_20trials_20261005`。图片案例分别为单臂 `warehouse_extra0_context101`、双臂 `crossing_001`、三臂 `crossing_cyclic`，以及四／五／六／八臂各自随机实验中的 `trial_001`。

本次验证覆盖源码语法、七种布局的变换矩阵、七种规划器初始化以及图片文件完整性，未重新运行全部规划和动力学实验。仿真模型不等同于真实机械臂参数辨识结果。

第三方依赖及外部 Panda 模型遵循各自许可证。本整理包没有自行新增 MIT、Apache 等开源许可授权；使用权限以仓库所有者明确提供的许可为准。
