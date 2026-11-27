# 仿真与外部资源

## 资源布局

~~~
assets/
  weights/phase2.pt
  weights/Wan2.2_VAE.pth
  weights/training_parent.pt
  environment.ply
  bin/dynamics_driver
  datasets/pilot17/
  unity/player/Tracker.x86_64
  unity/player/Tracker_Data/...
  unity/player/UnityPlayer.so
~~~

导入器可从既有工作区复制所需资源，也可用 `--phase2`、`--vae`、`--parent`、`--dataset`、`--unity-player`、`--map` 逐项指定。Unity 场景包含大体积二进制与人物、森林素材，因此保存在外部资源目录；源码仓库包含桥接器、动力学源代码、导入命令和资源哈希清单。使用者需要自行取得兼容的场景构建。

兼容 player 的 Assembly-CSharp.dll 包含离线采集组件，其初始化调用 AuthorAutoCollect.Install，且有 EnsureActors、RenderInto、EncodeDepthMillimetrePng 等接口。任意 YOPO／Flightmare 二进制不能保证可用。当前录像所用 player 的主要文件哈希保存在 [evidence/simulator_source.json](../evidence/simulator_source.json)，本地导入清单写到 assets/unity/manifest.json。重新编译捕获插件需要 `mono-mcs`；仅运行仿真不需要重编译。

## 启动

UnitySession 为每次测试创建独立 IO 目录，启动自己的 Unity 进程。使用 `--xvfb Xvfb` 创建私有虚拟显示器；已有桌面（例如 `DISPLAY=:0`）时可用 `--display :0`；未安装 Xvfb 时使用现有桌面。启动参数使用 Vulkan。结束时仅关闭该次测试自己创建的进程。

桥接器采用同步文件请求。RGB-D 捕获检查请求编号、同帧编号、相机位置和前向／上向。人物采用无标记渲染。环境变量 OFFLINE_WEARABLE_TAG=17 是历史桥接器启用人物接口的内部启动约定；每次公开采集请求使用 bare，人物上的辅助标记保持隐藏。

## 地面与碰撞

地面查询选择当前位置下方的支撑表面，避免将上方树冠当作地面。几何检查与地面返回值有独立有效标记。球形机身包络与 Unity 场景碰撞体相交是静态碰撞审计指标；人物动态接触另行评估。

控制驱动使用 SO3 控制、四旋翼动力学和电机模型。驱动每条输入执行 10 次 0.001 秒物理积分，并输出位置、速度、加速度和姿态。机身姿态来自动力学，不在拍照时强制水平。

## 演示模式

--events-only 让仿真继续记录高度、净空和近距事件，它重现 README 的观察方式。默认仿真入口遇到这些事件会终止本次测试。

当前演示是同步推进：目标、物理与图像时间一致，但计算耗时不会推动模拟时钟。模型推理延迟、传感器输送延迟与真实重规划截止时间需在独立实时环境中测试。
