# Difix refiner with a TAESD compatibility gate

Execution: **WORKLOAD_FAILED**. Full training completed: **False**. Prior PixArt result folders remain unchanged. Weights and prompt embeddings stay private.

Selected codec: `None`. Compatibility gate passed: **False**.

All scores compare against generated dynamic3DGS+Difix teachers, not real novel-view ground truth. These validation scenes also select checkpoints; no independent-test claim. M1 includes pinhole-filled pixels. Reference/prompt encoding and the explicit reconstruction front end are excluded from measured refiner latency. No reserved scenes, native archives, style training or orbit training.

[Frozen protocol](../../DIFIX_TAESD_TRAINING.md)

[Parity failure investigation and local verification](DEBUGGING.md). The run stopped at pipeline parity, before zero-shot quality tests or training; the compatibility quality gate was not evaluated.
