# TrackFlow-Amodal v6 全流程说明

## 1. 数据采集（`collector/episodes.py`）
- 通过 `scripts/run_unity_sim.sh` 启动独立 Headless Vulkan Unity 森林进程与 100 Hz SO3 动力学驱动；
- 专家规划器 `collector/adaptive_teacher.py` + `collector/cmpcc_engine.py` 调用 ROS-free CMPCC 求解器生成安全走廊约束轨迹，并经 `bounded_fit.py` 拟合有界 Bernstein 控制点；
- `collector/pack_episode.py` 将每条通过物理与可见性审计的回合打包为 `episode.h5`（含 `observations/`、`training/`、`privileged/`、`audit/` 四个分组）及 `trace.npz`。

## 2. 14 面 SFC 安全走廊预计算（`collector/precompute_sfc_corridors.py`）
- 读取 `simulation/assets/train_field.npz`（与 Unity 原生物理碰撞体一致的 3D 净空场），沿每条专家轨迹在 14 个方向（±X/±Y/±Z + 8 个对角）向外扩展直至触碰安全边界 `d_guard = 0.85 m`，写出 `sfc_corridors.npz`。

## 3. FastRAM 缓存构建（`scripts/build_fast_cache.py`）
- 多进程将多个专家与 DAgger `episode.h5` 预计算为连续 `numpy.memmap` 缓存（默认输出至 `/dev/shm/trackflow_fast_cache`），显著降低机械硬盘随机读取瓶颈，使 RTX 4070 单 epoch 训练时间缩短至 ~60–80 s。

## 4. 模型训练（`scripts/train_trackflow_amodal.py`）
- 支持 `--fast-cache`（推荐）与直接 `--data-dirs / --runs-manifest` 两种模式；
- 支持 `--use-bev`（开启 0.8 s 局部 BEV）、`--prompt-source truth|hog`、`--delay-jitter`（相机/检测时延鲁棒性）、`--dagger-repeat`（DAgger 恢复样本过采样）与 GPU 在线水平镜像增强（HFlip）。

## 5. 闭环评测与 DAgger 迭代（`collector/infer_unity.py`, `collector/dagger_collect.py`）
- `infer_unity.py` 在与采集完全一致的 Unity 森林 + 100 Hz SO3 动力学中以 25 Hz 闭环运行策略，实时维护 0.8 s 机载深度点云滚动窗口并构建局部 BEV；
- `dagger_collect.py` 在学生漂移接近危险净空、距离边界或丢目标时触发 CMPCC 专家接管，将恢复轨迹打包为新 `episode.h5`，用于下一轮混合训练。
