# Robot Wall-E 2.0 · 室内机器人导航、建图、重建与仿真

Go2 直行 **2.63 m**，原厂里程计只记录了 **2.18 m**，低估约 **17%**。我用点云配准和地图测量交叉检查这段位移，再把定位、感知和规划拆开验证。

本仓库收录我在团队项目中编写、修改、集成或参与验证的代码。团队提供底层导航主栈和 SCAN-Planner，我负责的工作包括里程计诊断、视觉语言导航部署、跟随规划接入、语义地图与三维重建，并参与仿真和运控验证。五个模块分别测试，尚未完成整机串联验收。

[离线测试入口](tests/check_offline.py) · [里程计配准](01_go2_navigation_and_vln/odometry_diagnosis/measured-distance-audit/registration_core.py) · [3DGS 伪影筛选](03_3d_reconstruction_and_3dgs/3dgs_artifact_filtering/artifact.py)

## 一、研究主线与核心成果

| 模块 | 核心问题 | 实测与验证结果 |
|---|---|---|
| **[01 Go2 定位、VLN 与跟随](01_go2_navigation_and_vln/)** | 原厂里程计定位误差溯源，端云 VLN 推理延迟与 MPC 调度抖动，端到端缺几何避障 | 直行 2.63 m vs 原厂 2.18 m（点云配准 2.63 m / 地图 2.65 m / AMCL 2.42 m），LightNav-0.5 FP8 两段日志中位数 **244 → 163 ms**（53/35 样本，非严格同场景 A/B），YOLO26n-pose + BoT-SORT + OSNet 跟随接入团队 SCAN-Planner，C++17 栅格膨胀/EDT/Dijkstra |
| **[02 显式三维语义地图](02_semantic_mapping/)** | 弥补纯端到端 VLN 缺乏长期空间记忆与跨区拓扑规划能力 | DualMap 在线建图与语义查询 18 项离线测试通过，HOV-SG 按 Go2 高度（0.12–0.55 m）修复后，B 区导航节点由 **3 → 899**，全图 **1,724** 节点全边净空通过（未实走跨区） |
| **[03 三维重建与 3DGS 伪影筛选](03_3d_reconstruction_and_3dgs/)** | 提升三维地图几何保真度与视觉渲染质量，剔除 3DGS 浮空/跨墙伪影 | LingBot-Map 滑窗推理使 77 对匹配帧相对深度分歧中位数降低约 **54.4%**，室内全景 80 视图 COLMAP + 2DGS 提取 203 万面网格，3DGS 3σ 椭球从 498,380 基元中筛出 **8,079** 个疑似伪影（1.62%） |
| **[04 Real2Sim 仿真与 Go2 运控](04_real2sim_simulation/)** | 构建可复现的实验室物理仿真场并探索四足强化学习速度跟踪 | 仿真房间净距误差 **−9.3 mm（−0.11%）**、3 片可动门扇复位通过，走廊另建 29 片门扇，Isaac Lab Go2 PPO 验证批次 **99.2 万**采样步（400 环境 × 20 轮 × 124 步） |
| **[05 机械臂抓取、门识别与 SmolVLA](05_extensions_arm_and_inspection/)** | 面向臂狗协同巡检的前置视觉抓取、门状态分类与 VLA 离线探索 | NERO MuJoCo+MoveIt 2 仿真红块深度去台面复测平面误差约 **2.8 mm**，D435i 门二分类测试集全图 **19/21**、人工审核 ROI **21/21**，SmolVLA 图像错位对照 MAE 0.7126 vs 0.7129（未优于保持基线 0.5641） |

### 3DGS 伪影筛选

![同一视角下四种高斯处理方式的渲染对比](docs/images/03/gaussian-comparison.png)

从左到右依次为原始渲染、删除疑似基元、定向压缩、仅显示疑似基元。第一行能看出遮挡变化，最后一行可以检查墙面和地面是否被误删。筛选比例反映候选数量，准确率还需要人工标注验证。

### Go2 物理仿真

![Go2 在室内仿真场景中的站立测试](docs/images/04/go2-standing.png)

图中展示了机器人在仿真场景中的初始站姿。站立测试用于检查模型放置和地面接触，行走控制与真机导航需分别验证。

## 二、仓库代码结构总览

```text
Robot-Wall-E-2.0/
├── README.md
├── docs/images/                               # 渲染对比与仿真截图
├── tests/check_offline.py                     # 61 项 CPU 离线单元测试
├── 01_go2_navigation_and_vln/                 # 【模块 01】Go2 定位诊断、LightNav（0→0.5）与跟随规划
│   ├── odometry_diagnosis/                    # 里程计 2.63 m vs 2.18 m 偏差排查与点云配准
│   │   ├── frames10-audit/                    #   1/10/25 帧点云累积与转向录包提取、分析、绘图
│   │   ├── measured-distance-audit/           #   ★ registration_core.py（FPFH+多尺度ICP配准）、地图/AMCL对照
│   │   └── toolbox_overlay/                   #   ★ go2_base.cpp & cloud_accumulation.cpp（时间戳对齐与滑窗累积）
│   ├── lightnav_v0_and_v05/                   # 视觉语言导航（VLN）两代端云部署
│   │   ├── v0/src/go2_lightnav/               #   ★ contract.py（RVQ Token 安全门控与停止归零）+ preview.py
│   │   ├── v05/jetson_client/                 #   ★ 机载运动栈：camera / client / state / transform(SE2补偿) / official_mpc(调度修复) / adapter / main / test_offline
│   │   ├── v05/step01_tracking/scripts/       #   GPU 服务端 FP8 量化启动、RVQ 离线解码复核（replay_rvq.py）
│   │   ├── v05/web_console/                   #   服务器侧轻量化 Web 控制台（demo.py + index.html）
│   │   └── tests/LightNav_MPC_check.py        #   离线纯数学 MPC 重投影与全向横移可达性对照脚本
│   └── following_and_planning/                # 动态人物跟随避障与 C++ 栅格规划
│       ├── follow/                            #   ★ recognition.py（双裁剪ReID）、footprint.py（3D反投影）、follow_goal.py（候选目标）、motion.py（站立门控）、scan_ros1.py + 4 份单测
│       └── grid/main.cpp                      #   ★ C++17 独立实现：GridMap、圆形障碍膨胀、EDT 与 Dijkstra
│
├── 02_semantic_mapping/                       # 【模块 02】显式三维语义地图（DualMap & HOV-SG）
│   ├── dualmap/                               # DualMap 增量式语义建图与 ROS 2 仿真联调
│   │   ├── scripts/                           #   ★ online_core.py（并发锁与ROS查询接管）、dualmap_node.py、control_node.py、observed_geometry.py + 18 项离线单测
│   │   ├── config/ & web/                     #   场景配置、CycloneDDS UDP-only 配置与 Web 交互界面
│   └── hov_sg/                                # HOV-SG 开放词汇场景图与跨区导航图修复
│       ├── scripts/                           #   ★ repair_go2_navigation.py（0.12–0.55 m 投影与安全弦回填，B区 3→899）、probe_go2_navigation.py、validate_queries_navigation.py
│       ├── docs/                              #   上游兼容性补丁（upstream-compatibility.patch）
│       └── config/ & web/                     #   脱敏配置模板与语义检索前端工作台
│
├── 03_3d_reconstruction_and_3dgs/             # 【模块 03】室内三维重建与 3DGS 空间伪影筛选
│   ├── lingbot_map_corridor/                  # ★ run_windowed.py / run_resampled.py / compare_windowed.py（4,320 帧走廊流式 vs 滑窗对照）
│   ├── colmap_2dgs_lab/                       # ★ prepare_panorama.py / reconstruct_706.py（80 视图 COLMAP）/ prepare_706_2dgs.py / extract_706_video_mesh.py
│   └── 3dgs_artifact_filtering/               # ★ artifact.py（memmap PLY 解析 + 3σ 椭球伪影筛选）、blend.cpp（C++17 高斯软渲染核）、test_geometry.py
│
├── 04_real2sim_simulation/                    # 【模块 04】室内场景 Real2Sim 与 Go2 RL 运控
│   ├── lab706_isaac_sim/                      # 仿真房间（3 片门扇）与走廊（29 片门扇）物理场景构建
│   │   ├── scripts/ & config/                 #   door_geometry.py、build_doors_usd.py、validate_doors.py、doors.json 等（21 文件 SHA-256 校验通过）
│   │   ├── alignment/ & merge/                #   房间-走廊轴向对齐与尺度合并脚本
│   │   ├── corridor/scripts/                  #   ★ build_scene.py / isaac_scene.py（走廊凸包碰撞拆分与 29 片铰链门构建）
│   │   ├── go2_standing/                      #   Go2 放入 仿真房间重力站立物理验收脚本
│   │   └── test_archive.py                    #   21 文件摘要、门扇数量与四元数单位性离线单测
│   └── isaac_lab_go2_rl/                      # Isaac Lab Go2 PPO 速度跟踪任务与验证配置
│       ├── go2_demo/tasks/.../mdp/rewards.py  #   ★ 自定义奖励项（关节偏离、实际能耗、足端打滑、二阶动作平滑）
│       ├── go2_demo/tasks/.../go2_demo_velocity.py # Go2 速度跟踪环境与课程配置
│       └── patches/ & validation_params.json  #   上游 rsl_rl 最小差异补丁与 99.2 万步验证批次参数
│
└── 05_extensions_arm_and_inspection/          # 【模块 05】机械臂视觉抓取、门识别与 SmolVLA 探索
    ├── nero_visual_grasp/                     # 松灵 NERO 七自由度机械臂视觉抓取
    │   ├── nero_pick_lab/                     #   ★ pick_place.py、vision_node.py、moveit_plan_node.py、nero_real_test_guard.py（MuJoCo+MoveIt2 仿真与真机只读防护）
    │   ├── nero_pick/                         #   统一抓取入口（main.py、pick_motion.py）与合成标定格式模板（*.example.json）
    │   ├── nero_vision/camera.py              #   Orbbec Gemini 336L RGB-D 对齐采集（环境变量注入序列号）
    │   └── yolo26/                            #   ★ graspgen_nero.py & nero_filter.py（STEP 夹爪凸包碰撞与 MuJoCo 离线 IK 过滤）
    ├── go2_door_recognition/                  # Go2 D435i 室内门状态识别
    │   ├── d435i_roi/                         #   108 张门图 ROI 初框生成与 Web 审核工具（prepare.py / review.py）
    │   └── deepdoors2_dinov3_binary/          #   ★ train_doors.py（DINOv3 冻结特征线性探测 vs Stage-4 微调）与常驻推理模板
    ├── smolvla_offline_exp/                   # ★ prepare.py / train.py / evaluate.py（80 步微调 + 双相机错位对照）+ 原始 metrics/check.json
    └── tests/test_offline_schemas.py          # 合成标定正交性、RFC 5737 模板与 SmolVLA 指标一致性单测（5 项）
```

---

## 三、核心代码导读

| 模块 | 关键源码文件 | 核心原理与工程改动要点 |
|---|---|---|
| **01** | [registration_core.py](01_go2_navigation_and_vln/odometry_diagnosis/measured-distance-audit/registration_core.py) | 体素下采样 + FPFH 多随机种子 RANSAC 粗配准 + 三阶段 Huber Point-to-Plane ICP，独立核实 2.63 m 真值位移 |
| **01** | [transform.py](01_go2_navigation_and_vln/lightnav_v0_and_v05/v05/jetson_client/transform.py) · [state.py](01_go2_navigation_and_vln/lightnav_v0_and_v05/v05/jetson_client/state.py) | 统一 Jetson 单调时钟轴做 50 ms 有界里程计插值，基于 SE(2) 相对变换 $T_{B(t_1)\leftarrow B(t_0)}$ 补偿端云推理延迟 |
| **01** | [official_mpc/\_\_init\_\_.py](01_go2_navigation_and_vln/lightnav_v0_and_v05/v05/jetson_client/official_mpc/__init__.py) · [adapter.py](01_go2_navigation_and_vln/lightnav_v0_and_v05/v05/jetson_client/adapter.py) | 保持官方单轮车 `mpc.py` 原样不动，修复 `_generation` 作废求解、单帧缺失急刹与 20 Hz 保活，子进程隔离 SDK2 并按 IPv4 绑定 CycloneDDS |
| **01** | [recognition.py](01_go2_navigation_and_vln/following_and_planning/follow/recognition.py) · [footprint.py](01_go2_navigation_and_vln/following_and_planning/follow/footprint.py) | 举手锁定自动裁除手臂干扰、OSNet 全身+躯干双裁剪加权相似度，关键点锁定躯干深度并反投影到 `odom` 坐标系 |
| **01** | [follow_goal.py](01_go2_navigation_and_vln/following_and_planning/follow/follow_goal.py) · [motion.py](01_go2_navigation_and_vln/following_and_planning/follow/motion.py) | SCAN 滑窗扇形候选目标筛选与 12 cm 滞回防抖，Go2 站立高度门控（≥0.20 m）、速度限幅与近区原地转向 |
| **01** | [grid/main.cpp](01_go2_navigation_and_vln/following_and_planning/grid/main.cpp) | C++17 独立实现 `GridMap`、圆形障碍物膨胀（`inflateObstacles`）、欧氏距离场（`computeEDT`）与 Dijkstra 搜索 |
| **02** | [online_core.py](02_semantic_mapping/dualmap/scripts/online_core.py) · [repair_go2_navigation.py](02_semantic_mapping/hov_sg/scripts/repair_go2_navigation.py) | DualMap 并发点云锁与 ROS 查询接管，HOV-SG 按 0.12–0.55 m 高度与光学外参逆推重构安全 Voronoi 图，替换危险切角弦 |
| **03** | [artifact.py](03_3d_reconstruction_and_3dgs/3dgs_artifact_filtering/artifact.py) · [blend.cpp](03_3d_reconstruction_and_3dgs/3dgs_artifact_filtering/blend.cpp) | `memmap` 零拷贝解析二进制 PLY，解码 3σ 协方差椭球筛选穿墙/浮空伪影，C++17 2D 高斯 Alpha-Blending 软渲染核 |
| **03** | [run_windowed.py](03_3d_reconstruction_and_3dgs/lingbot_map_corridor/run_windowed.py) · [reconstruct_706.py](03_3d_reconstruction_and_3dgs/colmap_2dgs_lab/reconstruct_706.py) | 走廊 10 fps 128 帧滑窗推理落盘对照，室内场景 5 视角 × 16 时刻 PyCOLMAP 标定相机组稀疏重建 |
| **04** | [build_scene.py](04_real2sim_simulation/lab706_isaac_sim/corridor/scripts/build_scene.py) · [rewards.py](04_real2sim_simulation/isaac_lab_go2_rl/go2_demo/tasks/manager_based/go2_demo/mdp/rewards.py) | 走廊视觉/碰撞分离建模与凹地板凸包拆分，Isaac Lab Go2 速度跟踪自定义能耗、足端打滑与二阶动作平滑奖励 |
| **05** | [nero_filter.py](05_extensions_arm_and_inspection/nero_visual_grasp/yolo26/nero_filter.py) · [pick_place.py](05_extensions_arm_and_inspection/nero_visual_grasp/nero_pick_lab/pick_place.py) | NERO STEP 夹爪凸包碰撞、体素场景检查与 MuJoCo 离线 IK 排序，MuJoCo + MoveIt 2 仿真抓取编排 |
| **05** | [train_doors.py](05_extensions_arm_and_inspection/go2_door_recognition/deepdoors2_dinov3_binary/train_doors.py) · [evaluate.py](05_extensions_arm_and_inspection/smolvla_offline_exp/evaluate.py) | DINOv3 ConvNeXt-Tiny 冻结特征线性探测 vs Stage-4 微调对照，SmolVLA 独立进程复现与双相机循环错位验证 |

---

## 四、本地离线测试

在仓库根目录使用独立 Python 环境即可运行全部 **61 项** CPU 离线单元测试（不启动机器人、相机、ROS 服务或 GPU 推理）：

```bash
python -m pip install numpy scipy opencv-python-headless pyyaml
python -B tests/check_offline.py
```

可选单独运行 C++17 离线内核验证：

```bash
# 1) 模块 01：二维栅格地图与圆形障碍膨胀
g++ -std=c++17 -O2 01_go2_navigation_and_vln/following_and_planning/grid/main.cpp -o grid_demo && ./grid_demo

# 2) 模块 03：3DGS 软渲染核编译检查
g++ -std=c++17 -O2 03_3d_reconstruction_and_3dgs/3dgs_artifact_filtering/blend.cpp -o blend_kernel
```


## 五、运行条件与验证范围

- 测试入口只执行 CPU 单元测试。真机程序另需相应硬件、驱动和本地标定，请先检查坐标系、速度限制与急停条件。
- 运行各模块需另行准备上游框架、模型权重、场景资产与数据。网络和标定示例仅用于说明格式，请在本地配置并避免提交真实凭据。
- HOV-SG 版本保留本地 CLIP 房间和物体分栏查询。
- 门状态识别的 ROI 由人工审核，21 张测试图的结果不能直接外推至新环境。SmolVLA 的离线误差未优于保持当前状态的基线。
