# TrackerFlow

基于 FlowPilot Phase 2 的目标条件无人机跟随研究。当前输入为深度图、自机状态和目标真值历史，输出 1.6 秒 Bernstein 位置轨迹。项目包含离线教师、RGB-D 采集、学生续训、推理和独立 Unity／SO3 仿真。

## 一分钟仿真

[观看完整 60 秒 RGB-D 视频](media/forest_follow_60s.mp4)

<video src="media/forest_follow_60s.mp4" controls width="900"></video>

![一分钟轨迹、速度和距离](media/forest_follow_60s_curves.png)

2026-11-27 记录使用当前学生权重。目标沿已检查的森林步行路线随机变速、停顿和折返，输入使用当前和过去的目标真值。相机跟随机身姿态，位置参考在 SO3／电机动力学中执行。图像和动力学同步推进，推理延迟尚未计入仿真时间。

| 本次记录 | 数值 |
|---|---:|
| 视频长度 | 60 秒 |
| 飞机峰值水平速度 | 5.05 m/s |
| 水平距离中位数 | 3.09 m |
| 最小水平距离 | 0.21 m |
| 首次高度偏低事件 | 5.52 s |
| 首次静态净空余量侵入 | 8.76 s |
| 机身包络相交检查记录 | 52.44 s |
| 中位推理耗时 | 73.9 ms |

这条视频运行时使用事件记录模式，碰撞、净空和高度事件继续写入日志。它展示了连续追赶能力，也暴露了高度下降、折返近距交会和障碍余量问题。数值来自 [原始报告](evidence/demo_60s.json) 和 [100 Hz 状态记录](evidence/demo_60s_trace.json)。当前结果尚未通过安全跟随验收。

## 当前模型

~~~mermaid
flowchart LR
  D[当前深度 160×96] --> W[冻结 Wan 编码器]
  W --> V[视频专家]
  S[25维自机与目标条件] --> A[动作专家]
  H[过去0.4秒的9个目标状态] --> M[目标历史MLP]
  E[实际与参考状态的9维偏差] --> M
  M --> A
  V <--> J[12层MoT联合交互]
  A <--> J
  J --> F[6步流匹配推理]
  F --> P[5个自由控制点]
  P --> B[加上PVA确定的3点]
  B --> T[1.6秒7阶Bernstein轨迹]
~~~

推理更新未来视频潜变量，通过隐空间交互指导动作。当前规划器使用单张深度图；采集的 RGB、目标真值及其时间戳同时保存在数据中。当前版本没有目标位置回归损失。偏航在仿真中由目标方位单独生成。

## 安装

建议使用独立的 Python 环境。GPU 测试环境是 Linux、Python 3.12、PyTorch 2.4 和 RTX 4070。

~~~bash
python -m venv .venv
source .venv/bin/activate
pip install -e '.[test]'
sudo apt-get install g++ libeigen3-dev libboost-dev mono-mcs xvfb ffmpeg libvulkan1
~~~

源码保留 FlowPilot 的网络、调度器和 Wan 实现，版本与归属见 [第三方说明](THIRD_PARTY.md)。上游大权重、Unity 场景和点云放在 Git 忽略的 assets 目录。仓库自带的 `weights/student.pt` 是学生增量，单独不能推理：还需要 Phase 2 底座与 Wan VAE，即 `assets/weights/phase2.pt` 和 `assets/weights/Wan2.2_VAE.pth`。缺失时入口会明确报错，而不是退回旧工作区。

已有原始工作区时，直接导入外部资源并编译本项目后端：

~~~bash
python -m tools.import_assets --workspace /path/to/TrackFlow
python -m tools.build_dynamics
python -m tools.build_capture
~~~

不依赖旧工作区目录结构时，可以逐项指定：

~~~bash
python -m tools.import_assets \
  --phase2 /path/to/ckpt_final.pt \
  --vae /path/to/Wan2.2_VAE.pth \
  --parent /path/to/trained_delta.pt \
  --dataset /path/to/pilot17 \
  --unity-player /path/to/Tracker-player \
  --map /path/to/environment.ply
python -m tools.build_dynamics
~~~

从上游下载 FP／Wan 权重：

~~~bash
python -m tools.import_assets --download-weights --unity-player /path/to/Tracker-player --map /path/to/environment.ply
python -m tools.build_dynamics
python -m tools.build_capture
~~~

Unity 导入器要求与本项目桥接器兼容的 Tracker player，其中的采集组件调用 AuthorAutoCollect.Install。场景构建版本和本地导入流程见 [仿真说明](docs/simulation.md)。安装系统依赖和下载权重需要网络，Unity 场景资源由使用者提供。重新编译 `simulation/UnityCapture.cs` 需要 `mono-mcs`；不重新编译时，导入的 player 仍可用于推理和仿真。

## 四个入口

**单样本推理**

~~~bash
python -m tools.infer --sample examples/pilot/window_009   --output outputs/inference --device cuda
~~~

**离线采集**

~~~bash
python -m tools.collect --limit 4 --output outputs/collection --xvfb Xvfb
~~~

该入口复用两段已有动力学记录中的实际状态，按计划重新计算教师轨迹，执行后渲染 17 对 RGB-D。随库的 planned_cases.json 包含 24 个候选，失败保留。它是受限的采集入口，空间覆盖范围见 [数据契约](docs/data.md)。

**训练**

~~~bash
python -m tools.train --dataset examples/pilot --output outputs/train_smoke   --steps 1 --device cuda
~~~

仓库自带一条训练来源样本和一条验证来源样本，用于验证端到端训练读取。完整 17 条数据导入后，可重做这次 200 步小批试训：

~~~bash
python -m tools.train --dataset assets/datasets/pilot17   --parent assets/weights/training_parent.pt   --output outputs/train_200 --steps 200 --device cuda
~~~

训练从现有学生权重续训，冻结视频专家与 Wan，更新目标编码、状态编码、动作解码器及最后一层动作块。目标历史覆盖 0.4 秒。12 条窗口用于训练，5 条按来源组留作验证；这批没有独立离线测试集。[训练记录](evidence/training_protocol.json)

**闭环仿真**

~~~bash
python -m tools.simulate --output outputs/closed_loop   --duration 60 --xvfb Xvfb
~~~

默认遇到高度、净空或近距事件会终止该次测试。复现视频中的完整事件记录模式：

~~~bash
python -m tools.simulate --output outputs/demo_60s   --duration 60 --events-only --xvfb Xvfb
~~~

输出视频位于 outputs/demo_60s/student/random60/full.mp4。目标使用真值输入，人物图像没有附加标记；该入口独立启动自己的 Unity 和动力学进程。没有安装 Xvfb 时，把 `--xvfb Xvfb` 换成 `--display :0`，或直接使用当前 `DISPLAY`。

## 已验证范围

本次导出在独立目录中做了以下检查，详细命令和结果见 [验证记录](docs/verification.md)：

- 7 个数据／几何契约单元测试通过；
- `tools.infer` 在 GPU 上完成单样本 6 步推理，输出 8×3 控制点；
- `tools.train` 用两条示例窗口完成 1 步续训，冻结 VAE／视频专家；
- `tools.build_dynamics` 从源码重编译 SO3／电机驱动；
- `tools.collect` 跑 3 个计划，`window_002` 生成可通过 17 帧契约加载的 clip；前两个计划按原记录不可行；
- `tools.simulate` 完成 1.2 秒闭环回放并写出视频，平均跟踪误差 0.013 m；
- 一分钟视频为 60.000 秒、960×310、H.264，SHA-256 与原始记录一致。

未在此环境验证：200 步试训的完整复现、`UnityCapture.cs` 重编译（缺少 `mono-mcs`）、真实硬件实时性、跨地图泛化。当前一分钟结果的碰撞／高度事件仍是已知限制。

## 仓库布局

~~~
trackflow/        模型扩展、推理、教师、几何和数据契约
tools/            采集、训练、推理、仿真、资源导入与构建
simulation/       Unity桥接C#与SO3动力学驱动
vendor/           固定版本FlowPilot和最小YOPO动力学源码
weights/          当前学生权重与归一化统计
examples/         两条完整示例、已记录自机状态与人物步行路线
evidence/         训练、时延和一分钟实验报告
media/            一分钟视频与结果图
docs/             架构、数据与仿真说明
~~~

[架构与训练边界](docs/architecture.md) · [数据字段与掩码](docs/data.md) · [仿真与资源](docs/simulation.md) · [验证记录](docs/verification.md)
