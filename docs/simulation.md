# 仿真环境与资产说明

## 1. 仓库内置仿真源码（Git 跟踪）

| 模块 | 路径 | 说明 |
|---|---|---|
| SO3 四旋翼动力学 | `simulation/so3_dynamics/` | 100 Hz SO3 位置/姿态控制 + 电机模型 + 二次阻力前馈（`driver.cpp`），零 ROS 依赖 |
| CMPCC 专家求解器 | `simulation/cmpcc_solver/` | 含 v3 加速度/速度包络/终端松弛/固定 rho 补丁与随库 OSQP，通过 `ros_shim/` 实现零 ROS 依赖编译 |
| Unity 同步采集桥接 | `simulation/unity_bridge/AuthorAutoCollect.cs` | 注入 Unity 场景的 C# 插件源码，通过文件 IPC 提供同步 RGB-D 渲染、地形查询、碰撞体净空查询与视线射线检测 |
| 森林离线净空场与起飞点 | `simulation/assets/` | `train_field.npz`（6 MB 物理净空与地形高度场）、`course_candidates.json`、`tag17.png` |

编译 C++ 后端：
```bash
bash scripts/build_all.sh
```

## 2. GitHub Releases 托管的大体积资产（Tag `v6.0.0`）

以下文件超过 GitHub 单文件 100 MB 限制，已打包发布在仓库 Releases 中：
- `trackflow_unity_forest_player_linux.tar.gz`：Linux x86_64 Unity 森林仿真器（含 `Tracker.x86_64`、`Tracker_Data/`、`AuthorAutoCollect.dll`、`UnityPlayer.so` 以及场景点云 `environment.ply`）
- `trackflow_amodal_v6_best.pt`：TrackFlow-Amodal v6 训练权重（`amodal_v6_bev_truth_run1/best.pt`）
- `SHA256SUMS.txt`：完整校验和清单

一键下载与校验：
```bash
bash scripts/download_sim_assets.sh
```

## 3. 无头显示与 Vulkan 运行要求
- 推荐使用 NVIDIA GPU + Vulkan ICD（`/usr/share/vulkan/icd.d/nvidia_icd.json`）配合 `Xvfb` 无头运行；
- 若未安装 `Xvfb`，可传入 `--display :0` 使用现有桌面显示；
- 若需要从源码重新编译 Unity C# 桥接插件，安装 `mono-mcs` 后运行 `python3 simulation/unity_bridge/build_capture.py`（日常仿真与评测无需重编译）。
