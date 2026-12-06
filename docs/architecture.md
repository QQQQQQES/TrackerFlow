# TrackFlow-Amodal v6 架构说明

## 1. 严格因果条件化（Causal-Clean Conditioning）

v6 彻底移除了可能导致闭环因果混淆（Copy-Last-Acceleration）的输入捷径：
- 上下文编码器**不接收**当前加速度 `a0`、多帧自机速度历史或重力倾角；
- 仅输入当前单帧机体系速度 `v0`（训练时叠加高斯噪声 `sigma = 0.2 m/s`）与期望跟随距离 `d_ref`；
- 精确 `v0` 仅用于 `BoundedBernsteinHead` 的 $C^1$ 边界连续性积分。

## 2. 多源机载感知编码

1. **深度-Only ResNet-18 + MinPool 6×10 几何特征**：
   - 采用 2×2 有效最小值池化（`minpool2x2_depth_mm`）将 `270×480` 降采样至 `135×240`，避免细树干在常规双线性缩放下消失；
   - 保留 6×10 空间深度几何网格 token 与时间-时延位置编码（Delay PE）；
   - 训练时引入 Dense Person Heatmap 辅助头（监督来自 `audit/person_mask`），输出可微软注意力目标 token。
2. **0.8 s 因果局部 BEV 障碍物编码（`trackflow/local_bev.py`）**：
   - 仅使用时间戳 $\le t_{\text{latest}}$ 的历史深度帧反投影点云，并变换至当前锚点 FLU 机体系；
   - 栅格化为 `3 × 32 × 32` 局部障碍图（覆盖前方/侧向树林障碍），编码为 16 个空间 BEV tokens，赋予策略短时记忆以应对侧向绕树时的视野盲区。

## 3. 联合 Amodal Flow Matching DiT（21 Tokens）

4 层 Cross-Attention DiT（`d_model = 256`）在共享潜空间内联合去噪：
- 4 个自机加速度 Bernstein 控制点（`a_ctrl`）
- 5 个偏航角速度 Bernstein 控制点（`w_ctrl`）
- 12 个未来 0.96 s 步长的 Amodal 目标三维位置（`target_traj`，在遮挡期间仍持续推理目标轨迹）

采用 Logit-Normal 时间采样 + 15% 精确 `t = 0` 锚点，使模型在 2 步 Euler 积分下即可在 ~13.7 ms 内输出高质量轨迹。

## 4. 有界 Bernstein 动力学投影与 14 面 SFC 监督

- `BoundedBernsteinHead` 利用 13 个固定单位法向量构成的凸多胞体，以闭式可微方式投影控制点，严格保证整个 $[0, 0.96\,\text{s}]$ 轨迹区间内 $\|\mathbf{a}(t)\|_2 \le 6.8\,\text{m/s}^2 < 7.0$ 且 $|\dot{\psi}(t)| \le 1.50\,\text{rad/s} < 1.57$；
- 训练损失 `TrackFlowAmodalLoss` 联合优化 Flow Matching、Waypoint/Gap 一致性、14 面 Safe Flight Corridor（SFC）障碍走廊约束、净空辅助监督、可见性预测与目标热图损失。
