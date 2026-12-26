# PIEN v1.0 Release Notes

Release/tag: `pien-ivc-v1.0`
Date: 2026-12-26

## Included

- PIEN model, Dirichlet evidence readout, gated diagonal recurrence, matched
  self-attention controls, GRU and causal-convolution controls.
- CC-FER active-view training, evaluation, nested source-group validation,
  fixed-action, ablation, calibration, duplicate-audit, and profiling scripts.
- Factor manifest, nested-CV fold manifest, primary summaries, five
  core-only PIEN checkpoints, and manuscript figures.
- Corrected batch-16 throughput calculation and updated raw profile summary.
- Formal data provenance/ethics statement and citation metadata.

## Scientific boundaries

- The core-only classifier reads the Dirichlet posterior; the recurrent state
  does not enter class logits directly.
- The 190-instance fixed test is development-exposed and secondary.
- Attention controls are parameter- or FLOP-matched under the shared PIEN
  training recipe, without an independent equal-budget hyperparameter sweep.
- AffectNet is a same-corpus stress test and does not establish cross-corpus
  generalization.
- The release does not support claims of AGI, consciousness, intent
  causality, or a unique diagonal-SSM advantage over matched GRU.
