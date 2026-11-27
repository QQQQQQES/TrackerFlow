# Working conventions

- Run commands from the repository root, using the four tools entry points documented in README.
- Keep weights, scene binaries, map files and full datasets in ignored assets.
- Keep future target truth out of student inputs. The offline teacher may use the known target route.
- Preserve source-group splits. Overlapping windows from the same rollout stay together.
- Treat reference geometry, actual dynamics, visual visibility and detector success as distinct measured quantities.
- Validate image/state timestamps and camera pose before adding a sample.
- Record failed and timed-out collection attempts in the output report.
- The demo is a truth-conditioned simulation with recorded collision/height events.
- Event-only execution is an explicit simulation observation mode.
- Keep upstream notices when changing vendored components.
