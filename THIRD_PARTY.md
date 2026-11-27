# Source attribution

- FlowPilot code is vendored from https://github.com/flyingbitac/FlowPilot at commit f29f1bfee1399c96e5fd384276d5d7a09876286b. Its Apache-2.0 license and third-party notices are retained under vendor/FlowPilot.
- Wan2.2 VAE implementation and weights retain the Alibaba Wan authors' terms. Weights are obtained separately from the original distribution. The adapted implementation is attributed in the FlowPilot notices and source header.
- The minimal SO3/quadrotor dynamics files originate from the YOPO-Tracker controller workspace, https://github.com/QQQQQQES/YOPO-Tracker and its upstream controller dependencies. The supplied workspace MIT notice is retained in vendor/yopo_dynamics/LICENSE. The dynamics include was adapted to the system Boost installation.
- simulation/motor.inc preserves the motor-control implementation extracted from that controller. simulation/dynamics_driver.cpp connects these dynamics to the isolated replay protocol.
- Unity binaries, forest/person assets and native dependencies are imported separately. The local player contains the existing offline capture hook; the matching C# bridge is shipped as simulation/UnityCapture.cs.
- Project-specific extensions and scripts are a research snapshot. The repository owner has not selected a separate root license for these files. Component-specific upstream licenses remain in place.
