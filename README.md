# TrackFlow-Amodal v6

**面向丛林动态目标跟随的端到端因果深度 + 局部 BEV + 联合流匹配规划器**

`v6` 分支整理了最新的 **TrackFlow-Amodal v6**（`TrackFlowAmodal_v6_FastRAM_LocalBEV0p8s_TruthPrompt`）完整代码与仿真环境，包含：

- **数据集采集**：原生 Unity 森林仿真 + 100 Hz SO3 四旋翼动力学 + ROS-free CMPCC 专家采集、14 面 Safe Flight Corridor (SFC) 多胞体预计算、以及 `/dev/shm` FastRAM 缓存构建
- **模型训练**：21.86M 参数深度-only 端到端策略（6×10 MinPool 深度几何 + 0.8 s 因果局部 BEV 障碍物编码 + 21-token 联合 Ego/Target Flow Matching DiT + 13 面凸包有界 Bernstein 动力学投影）
- **闭环推理与 DAgger**：25 Hz 原生 Unity 闭环推理评测（2 步 Euler 推理 ~13.7 ms）、视频/轨迹录制与 Student-in-the-Loop DAgger 恢复数据采集
- **完整仿真环境**：Unity 桥接源码（C#）、SO3 动力学 C++ 源码（含二次空气阻力前馈）、ROS-free CMPCC C++ 求解器源码（含 OSQP），以及托管在 GitHub Releases 的 Unity Linux 森林仿真器与最新 v6 权重

![TrackFlow-Amodal Architecture](media/TrackFlow_Amodal_v5_CVPR_Arch_ZH.png)

---

## 目录结构

```text
.
├── trackflow/                     # TrackFlow-Amodal v6 核心模型、损失、动力学与数据缓存
│   ├── amodal_model.py            #   深度+Prompt ResNet18 + 0.8s Local BEV + Joint Flow DiT
│   ├── amodal_losses.py           #   Rectified Flow + 14-face SFC + Clearance Aux + Heatmap 损失
│   ├── bernstein_dynamics.py      #   C1/C2 有界 Bernstein 头（13 面凸包精确加速度/角速度投影）
│   ├── local_bev.py               #   0.8s 严格因果机载局部 BEV 障碍栅格与 2x2 valid-MinPool
│   └── fast_cache_dataset.py      #   /dev/shm memmap 高速数据集与 GPU HFlip/噪声/时延抖动增强
├── scripts/                       # 顶层入口脚本
│   ├── build_all.sh               #   一键编译 SO3 动力学驱动 + ROS-free CMPCC 求解器
│   ├── download_sim_assets.sh     #   一键从 GitHub Releases 下载 Unity 仿真器与 v6 权重
│   ├── run_unity_sim.sh           #   统一 Unity 仿真启动器（专家采集 / 闭环评测 / DAgger）
│   ├── build_fast_cache.py        #   构建 /dev/shm FastRAM 训练缓存（135x240 深度 + BEV + SFC）
│   └── train_trackflow_amodal.py  #   TrackFlow-Amodal v6 训练入口（bf16 + EMA + DAgger 过采样）
├── collector/                     # 数据采集、SFC 预计算、DAgger 与 Unity 闭环推理栈
│   ├── episodes.py                #   CMPCC 专家教师轨迹采集（自动打包 episode.h5）
│   ├── dagger_collect.py          #   Student-in-the-Loop DAgger 危险接管恢复采集
│   ├── infer_unity.py             #   纯端到端闭环 Unity 推理评测与指标/视频记录
│   ├── precompute_sfc_corridors.py#   14 面 Safe Flight Corridor 离线预计算
│   ├── pack_episode.py            #   HDF5 episode.h5 打包器
│   ├── dataset.py                 #   直接读取 episode.h5 的 PyTorch Dataset
│   ├── render_preview_video.py    #   多视图评测视频渲染
│   └── ...                        #   CMPCC 教师、Unity 文件 IPC、视觉遮挡与控制辅助模块
├── simulation/                    # 完整仿真环境源码与轻量地图资产
│   ├── assets/                    #   train_field.npz (6 MB 精确物理净空场), course_candidates.json, tag17.png
│   ├── unity_bridge/              #   AuthorAutoCollect.cs (Unity 同步 RGB-D/几何/射线桥接)
│   ├── so3_dynamics/              #   100 Hz SO3 动力学驱动源码（含二次阻力前馈 + YOPO 动力学）
│   └── cmpcc_solver/              #   ROS-free CMPCC v3 求解器源码 + 随库 OSQP C 源码
├── configs/                       # v6 参考训练配置与验证指标
├── docs/                          # 架构、全流程与仿真环境详细文档
├── media/                         # 架构图（中/英文）
└── tests/                         # 模型、BEV、动力学与 C++ 后端自动化冒烟测试
```

---

## 快速开始

### 1. 环境安装

建议在 Linux + CUDA GPU（如 RTX 4070 12 GB）环境下使用 Python 3.8–3.12：

```bash
git clone -b v6 https://github.com/QQQQQQES/TrackerFlow.git
cd TrackerFlow

# 系统编译与无头渲染依赖（无需 ROS！）
sudo apt-get update
sudo apt-get install -y g++ cmake libeigen3-dev libyaml-cpp-dev xvfb ffmpeg libvulkan1

# Python 依赖
pip install -r requirements.txt
pip install -e '.[dev]'
```

### 2. 编译 C++ 仿真后端（SO3 动力学 + ROS-free CMPCC 求解器）

```bash
bash scripts/build_all.sh
```

编译产物位于 `assets/bin/dynamics_driver` 与 `assets/bin/cmpcc_finite_solver`。无需安装 ROS Noetic。

### 3. 下载 Unity 森林仿真器与最新 v6 权重（GitHub Releases）

由于 Unity 森林场景包（`sharedassets0.assets.resS` 477 MB、`environment.ply` 119 MB）和 v6 checkpoint（`best.pt` 334 MB）超过 GitHub 单文件 100 MB 限制，已打包托管在当前仓库的 GitHub Releases（Tag `v6.0.0`）：

```bash
bash scripts/download_sim_assets.sh
```

脚本会自动校验 SHA-256 并准备：
- Unity Linux 森林仿真器：`assets/unity/player/Tracker.x86_64`
- TrackFlow-Amodal v6 权重：`assets/weights/v6_best.pt`

---

## 全流程使用指南

### 阶段 1：专家数据集采集（Unity + 100 Hz SO3 + CMPCC）

```bash
bash scripts/run_unity_sim.sh --fixed-rho \
  --episodes 30 --seed 2026
```

每个成功回合自动打包为 `outputs/unity_runs/<run_id>/episodes/ep_XXXX/episode.h5` 与 `trace.npz`。

### 阶段 2：14 面 SFC 安全走廊预计算

```bash
python3 collector/precompute_sfc_corridors.py \
  --runs-dir outputs/unity_runs/<run_id> \
  --map-file simulation/assets/train_field.npz
```

### 阶段 3：构建 `/dev/shm` FastRAM 训练缓存

预计算 2×2 有效 MinPool `135×240` 深度图、0.8 s 因果局部 BEV 栅格（`3×32×32`）、真值/HOG Prompt 与 SFC 多胞体约束：

```bash
# 先写入包含各采集目录路径的 manifest 文件（每行一个路径）
python3 scripts/build_fast_cache.py \
  --runs-manifest /path/to/expert_runs.txt \
  --dagger-manifest /path/to/dagger_runs.txt \
  --out-dir /dev/shm/trackflow_fast_cache \
  --bev-window-s 0.8 \
  --workers 8
```

### 阶段 4：训练 TrackFlow-Amodal v6

```bash
python3 scripts/train_trackflow_amodal.py \
  --fast-cache /dev/shm/trackflow_fast_cache \
  --use-bev \
  --prompt-source truth \
  --delay-jitter \
  --dagger-repeat 2 \
  --epochs 18 \
  --batch-size 16 \
  --grad-accum 2 \
  --lr 4e-4 \
  --val-every 3 \
  --sample-steps 2 \
  --out-dir outputs/amodal_v6_run1
```

> 也支持直接读取原始 `episode.h5` 训练（不传 `--fast-cache`，传入 `--data-dirs` 或 `--runs-manifest`）。

### 阶段 5：Unity 闭环推理评测与视频录制

```bash
bash scripts/run_unity_sim.sh --infer-unity \
  --checkpoint assets/weights/v6_best.pt \
  --episodes 8 \
  --seed 20261206 \
  --replan-ms 40 \
  --steps 2 \
  --pure-e2e \
  --gt-prompt \
  --render-video
```

### 阶段 6：Student-in-the-Loop DAgger 采集

学生在 Unity 中以 25 Hz 自主飞行；当接近树干（`clr < 0.82 m`）、跟随距离越界或目标丢失风险出现时，CMPCC 专家即时接管示范安全恢复，仅保留物理验证通过的恢复锚点：

```bash
bash scripts/run_unity_sim.sh --dagger --fixed-rho \
  --checkpoint assets/weights/v6_best.pt \
  --episodes 20 \
  --seed 20261206
```

---

## v6 参考训练与推理指标

来自 `configs/v6_train_config.json`（`amodal_v6_bev_truth_run1`，RTX 4070 12 GB，bf16）：

| 指标 | 数值 |
|---|---:|
| 模型参数量 | 21.86 M |
| 输入分辨率 | `135 × 240` MinPool 深度 + `3 × 32 × 32` (0.8 s Local BEV) |
| 训练数据规模 | 93 专家回合 + 95×2 DAgger 回合（14,717 anchors） |
| 验证数据规模 | 33 回合（2,329 anchors） |
| 峰值显存占用 | 1,285 MB |
| 最佳验证 Ego ADE | 0.090 m |
| 最佳验证 SFC 违约损失 | 0.0028 |
| 动力学凸包违约率（加速度 / 偏航角速度） | 0.0% / 0.0% |
| Unity 闭环平均推理耗时（2 步 Euler） | ~13.7 ms（25 Hz 实时余量充足） |

---

## 自动化验证

```bash
pytest -q tests/test_v6_smoke.py
```

更多说明见：[架构说明](docs/architecture.md) · [全流程文档](docs/pipeline.md) · [仿真与资产说明](docs/simulation.md)
