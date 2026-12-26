# PIEN Manuscript Evidence Audit

Audit date: 26 December 2026

All BM-F1 values in the manuscript are the arithmetic mean of Macro-F1 at
budgets 1..5. BM-F1 is a discrete budget-mean score, not a continuous
trapezoidal area or standard AU-FER integral. Older evaluation records that
stored a different legacy scalar were recomputed from the five budget
metrics/predictions before being used in the paper.

## Scope and selection audit

- The 190-instance fixed test was not used for checkpoint selection. The
  residual/STOP configuration comparison did consider validation and test
  behavior, so the core-only test score is secondary rather than a fully
  blind architecture-selection estimate.
- The main five-fold source-group report now uses nested source-group
  validation: inner source-group validation selects the best epoch and the
  outer held-out fold is evaluated once. Training seeds 0--2 are reported.
- The AffectNet active protocol shares the AffectNet corpus with frozen
  encoder pretraining. Its active test split was not used to train or select
  the encoder, but the experiment is a same-corpus stress test rather than
  cross-domain generalization.
- GRU/causal-convolution and evidence-update controls now have five-seed
  validation/test estimates. GRU is statistically indistinguishable from PIEN
  and evidence-specific increments are treated as provisional.

## Primary core-only comparison

| Split | Method | BM-F1 | B3 | ECE@B3 | NLL@B3 | Brier@B3 |
|---|---|---:|---:|---:|---:|---:|
| Validation | PIEN | 0.754465 +/- 0.008674 | 0.757606 +/- 0.013151 | 0.097770 | 0.816764 | 0.374649 |
| Validation | TM-param | 0.694916 +/- 0.012634 | 0.703995 +/- 0.013168 | 0.189043 | 0.990462 | 0.466811 |
| Validation | TM-flop | 0.701719 +/- 0.014054 | 0.708440 +/- 0.009504 | 0.192174 | 0.996735 | 0.469043 |
| Fixed test | PIEN | 0.719015 +/- 0.017441 | 0.721218 +/- 0.017770 | 0.091983 | 0.876666 | 0.406789 |
| Fixed test | TM-param | 0.636632 +/- 0.007784 | 0.641324 +/- 0.007934 | 0.157605 | 1.025539 | 0.482970 |
| Fixed test | TM-flop | 0.635503 +/- 0.014121 | 0.630524 +/- 0.013694 | 0.147999 | 1.032036 | 0.485504 |

Five-seed mean BM-F1 gains: validation 5.2747-5.9549 points; fixed test
8.2383-8.3512 points. Paired seed signs are positive for BM-F1 and B3 in
5/5 seeds against both controls.

## Paired bootstrap

Five-seed ensemble CIs are in `../PIEN_paired_bootstrap_v1_verified.json`:

- validation: +0.0926 [0.0464, 0.1426] and +0.0794 [0.0327, 0.1304];
- fixed test: +0.0929 [0.0360, 0.1513] and +0.1019 [0.0449, 0.1612].

## Nested five-fold source-group CV (seeds 0-2)

- PIEN: 0.695514 +/- 0.038765 over 15 seed-fold estimates.
- TM-param: 0.665387 +/- 0.048801.
- TM-flop: 0.657098 +/- 0.039809.
- Positive PIEN-minus-control seed-fold pairs: 12/15 and 14/15. Because the
  observations share folds and training seeds, the manuscript reports these
  counts descriptively rather than as independent-sample p-values. Fold-mean
  signs are 4/5 and 5/5.
- Mean paired BM-F1 gains: 3.0126 and 3.8416 points.
- Pooled 1,093-instance out-of-fold three-seed ensemble:
  PIEN 0.708358; TM-param 0.666820; TM-flop 0.659710.
- Pooled ensemble gains: +4.1537 [+2.0345,+6.3379] and
  +4.8648 [+2.7325,+7.0641] points.
- Pooled out-of-fold macro-F1 at B1--B5:
  PIEN 0.709828/0.708934/0.707085/0.708920/0.707021;
  TM-param 0.666521/0.667835/0.667962/0.667814/0.663970;
  TM-flop 0.661837/0.660889/0.662782/0.658335/0.654705.

Source: `../PIEN_nested_source_group_cv_3seed_summary.json` and
`../PIEN_Supplementary_2026-12-26/results/nested_source_group_cv_manifest.json`.

## Component ablations

- Core-only reference: validation/test BM-F1 0.754465/0.719015.
- Residual on, STOP off: 0.752741/0.715878.
- Residual off, STOP on: 0.745083/0.719935.
- Residual on, STOP on: 0.760597/0.709790.
- SADL off: 0.748241/0.709875.
- Deterministic world: 0.752526/0.716665.
- GRU state 192: validation/test BM-F1 0.750611/0.717825.
- GRU state 185 (814,155 total core parameters):
  validation/test BM-F1 0.742632/0.721598.
- Causal convolution: validation/test BM-F1 0.724321/0.685362.
- Dirichlet reference: 0.746726; no reweighting: 0.742497; probability
  average: 0.740146; log pooling: 0.740366 (validation, matched 20 epochs).
  Corresponding test values are 0.709655, 0.699409, 0.707276, and 0.707999.

Validation/test sources: `../PIEN_component_ablation_summary.json` and
`../PIEN_supplementary_ablation_summary.json`.

## Parameter-matched GRU and fixed-action controls

- Matched-GRU test BM-F1 difference PIEN minus GRU is -0.00326 with bootstrap
  95% CI [-0.01934,+0.01308].
- Original-GRU test difference is +0.01147 with CI [-0.01368,+0.03825].
- GRU state 185 uses 6,013,050 FLOPs per five-view feature episode and 5.27 ms
  cached latency, versus 5,897,472 FLOPs and 5.76 ms for PIEN.
- Cyclic fixed-action test BM-F1 is 0.727210 (PIEN), 0.637374 (TM-param), and
  0.633548 (TM-flop); ensemble gains are +0.0908 [+0.0320,+0.1492] and
  +0.0955 [+0.0359,+0.1542].
- Random-fixed test BM-F1 is 0.723731, 0.637755, and 0.632349; ensemble gains
  are +0.0980 [+0.0392,+0.1567] and +0.0981 [+0.0387,+0.1575].

## Dataset audit

- Condition-rule boundary gaps were positive in all 1,283 source groups.
  The nominal `lowres` generator regime uses Gaussian blur; the released
  loader reconstructs a low-Laplacian blur stratum from the lowest five
  Laplacian energies. The blur stratum exceeded its instance brightness
  median for 49.8% of views; no ground-truth generation log was available.
- Exact decoded-pixel SHA-256 overlap between 1,283 CC-FER originals and
  33,478 AffectNet8 images is 0. No zero-distance dHash match occurred; all
  15 Hamming-distance <= 2 candidates were visually confirmed distinct faces.

## Same-corpus AffectNet stress test and calibration

- PIEN validation/test BM-F1: 0.643805/0.611772.
- TM-param validation/test BM-F1: 0.648427/0.620213.
- TM-flop validation/test BM-F1: 0.646192/0.617522.
- Raw ECE B1/B3/B5: PIEN 0.0877/0.0563/0.0610; TM-param
  0.1118/0.0417/0.0354; TM-flop test ECE@B3 is 0.0498 +/- 0.0138.
- Temperature-scaled ECE B1/B3/B5: PIEN 0.0520/0.0611/0.0565; TM-param
  0.0428/0.0483/0.0483.

Source: `../PIEN_external_active_fixed10_summary.json`.
Three-method source: `../PIEN_external_active_three_method_summary.json`.

## Intent intervention correction

Using the unified BM-F1 definition, final fixed-test seed-0 values are:
normal 0.7115, zero 0.7238, random 0.7220, opposite 0.7237. The manuscript
uses these recomputed values rather than the legacy scalar stored in earlier
JSON metadata.

## Profile values

- Core parameters: PIEN 815,526; TM-param 818,054; TM-flop 744,038.
- FLOPs per 5 views: 5,897,472; 8,137,472; 5,904,512.
- Full-pipeline batch 1 mean: 19.89/20.38/21.01 ms, with percentile 95%
  intervals 19.59--21.08/20.04--21.73/20.04--23.72 ms.
- Full-pipeline batch 16 total time per 16-episode batch:
  37.64/37.75/37.84 ms, corresponding to measured wall-clock throughputs of
  424.6/423.3/422.3 episodes/s and
  2.35/2.36/2.37 amortized ms/episode. Earlier table rows that placed
  37.64 ms in an ms/episode column and 26.5 in an episodes/s column treated
  batches/s as episodes/s and are superseded.
- Batch-1 peak memory: 134.35/134.36/134.08 MB.
