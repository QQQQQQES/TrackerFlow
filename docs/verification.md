# 导出验证

验证日期 2026-11-27。把 `git archive HEAD` 解包到独立临时目录（不包含 `.git` 和 `assets`），再用 `tools.import_assets --workspace` 复制 4.2 GB 外部资源；复制完成后 `find assets -type l` 为空，运行时不依赖原工作区。原始路径只在导入阶段使用。

环境：Linux、Python 3.12.16、PyTorch 2.4.1+cu121、RTX 4070、`DISPLAY=:0`（本机未安装 Xvfb）。原始数值在 [export_verification.json](../evidence/export_verification.json)。

## 结果

| 检查 | 命令 | 结果 |
|---|---|---|
| 单元测试 | `python -m pytest -q` | 7 passed |
| 语法编译 | `python -m compileall -q trackflow tools tests` | exit 0 |
| 单样本推理 | `python -m tools.infer --sample examples/pilot/window_009 --output ... --device cuda` | 输出 8×3 控制点，6 步 |
| 续训冒烟 | `python -m tools.train --dataset examples/pilot --parent assets/weights/training_parent.pt --steps 1` | exit 0；1 训练窗、1 验证窗 |
| 动力学重编译 | `python -m tools.build_dynamics` | exit 0 |
| 闭环冒烟 | `python -m tools.simulate --duration 1.2 --events-only --display :0` | 1.2 s 完成，跟踪均值 0.0133 m，中位推理 71.4 ms |
| 采集冒烟 | `python -m tools.collect --limit 3 --display :0` | 2 个计划不可行，1 个成功并生成可加载 clip |
| 一分钟视频 | `ffprobe`、`sha256sum` | 60.000 s、960×310、H.264、17,209,197 B；哈希与 provenance 一致 |

续训冒烟的前后指标（仅说明入口可运行，不构成模型改进结论）：

~~~
before  train mean position 1.1052 m   validation 0.5913 m
after   train mean position 1.0974 m   validation 0.5871 m
~~~

采集冒烟复用随库的两段动力学记录，`window_000`／`window_001` 的失败与原始 24 例记录一致（初始制动约束不可行）；`window_002` 通过，人物最近水平距离 2.5144 m，未来 9／9 帧可见，`clip.npz` 能被 `load_snapshot` 按 17 帧契约读取。它只验证入口与契约，不代表地图覆盖或安全验收。

## 未验证

- `tools.build_capture` 未在本机运行：缺少 `mono-mcs`。导入的 player 中已有可用的 `AuthorAutoCollect.dll`，推理、训练、采集和仿真不需要重新编译该插件。
- 200 步、12 训练窗／5 验证窗的完整重训未重跑；只重复了 1 步冒烟。
- 一分钟视频录制于本次可移植导出之前，其碰撞／高度事件按原记录保留，未重新验收。
- 未计入推理延迟对闭环时间的影响，也未验证真实硬件时延、跨地图泛化或实时安全边界。

## 资源与许可

`assets` 目录被 Git 忽略，包含 Phase 2、Wan VAE、Unity player、点云和 pilot17 数据。使用者需自行取得兼容场景与上游权重。FlowPilot、Wan 和 YOPO 动力学的版本与许可见 [THIRD_PARTY.md](../THIRD_PARTY.md)。
