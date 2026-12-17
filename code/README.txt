核心代码与场景效果图交付包（2026-12-17）

范围：1、2、3、4、5、6、8 臂，不含七臂。
未包含具体实验数值文件、轨迹数组、训练数据、权重、视频和默认 demo 模板。

目录：
  core/panda_planner/       可调用的核心实现：Diffusion、样条 SQP、训练、碰撞、动力学和显示后端
  arm_scene_configs.py     集中提供各臂数布局规则和 make_planner 调用入口
  effects/Narm/            每种臂数的场景图与空间轨迹图（历史结果复制）

调用方式：
将本目录加入 Python 模块搜索路径，导入 arm_scene_configs 中的 make_planner。
提供 arms、checkpoint（已有权重文件）、resources（已有资源目录），再调用
planner.plan(start, goal, obstacles)。起终点为 N×7 关节角，单位 rad；障碍使用世界坐标 m。
返回 result.success、q、dq、ddq、tcp 等字段。失败轨迹不可当作可执行结果。

本机可用资源：
/Users/zjin73/Desktop/Master/robot/panda_generative_planner/src/panda_planner/resources
本机可用权重：
/Users/zjin73/Desktop/Master/robot/panda_generative_planner/weights/default/checkpoint.pt
运行环境：
/Users/zjin73/Desktop/Master/robot/.venv_panda_generative/bin/python

这是源码包，不是包含模型资源的独立运行发行版。复制到另一台机器时，需另行配置
依赖库、Panda URDF/网格、代价球模型配置、网络配置及已训练权重。
core/paths.py 增加 PANDA_PLANNER_RESOURCES / PANDA_PLANNER_WEIGHTS 环境变量入口；
原项目文件未修改。直接导入 core 下 panda_planner 前需先设置资源环境变量。

布局说明：
单臂原点；双臂 ±0.55 m；三臂半径 0.62 m。
四/五/六/八臂默认采用历史随机布局范围，不绑定某次实验。
randomized=False 使用范围中点和等角间距。
exact_inward=True 使机械臂严格朝向圆心；False 保留历史小幅朝向扰动。
此函数只生成安装位姿，不保证任意起终点可达或无碰撞。

效果图来源（历史主目录 mpd_panda_all_arms_20trials_20261005）：
1: single_arm/figures/cases/warehouse_extra0_context101
2: dual_arm/figures/cases/crossing_001
3: three_arm/figures/cases/crossing_cyclic
4: four arm/random_suite_50/figures/cases/trial_001
5: five arm/random_suite_10/figures/cases/trial_001
6: six arm/random_suite_10/figures/cases/trial_001
8: eight arm/random_suite_3/figures/cases/trial_001
图片只是对应臂数的历史展示，不声称由本次任意 seed 生成的布局重算得到。
本次未重新训练或仿真；旧版 Full / D–F–S 不在此核心库默认流程中。
