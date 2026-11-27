# Export verification

The export is verified from its own repository root and from a relocated source tree. Results and exact commands are recorded in evidence/export_verification.json.

The shipped demo predates this portable export. Its video SHA-256 and original metrics are retained. Source portability checks, a one-step training smoke test and a bounded closed-loop smoke test verify the exported entry points. They do not establish safety or cross-map generalization.

The source model's original 200-step fit used 12 train and 5 validation windows. The new export can run the same trainer on the local full dataset and parent checkpoint. The two included examples support an end-to-end smoke test with a deliberately tiny source split.

The original one-minute runtime used fixed six-step eager inference. CUDA Graph timing is a separate single-input result.
