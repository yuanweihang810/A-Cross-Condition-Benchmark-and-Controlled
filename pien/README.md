# PIEN: Gated Recurrence versus Matched Self-Attention on CC-FER

Release `pien-ivc-v1.0` contains the code, manifests, selected checkpoints,
figures, and main machine-readable summaries for:

> **PIEN: Gated Recurrence versus Matched Self-Attention for Active-View FER
> on CC-FER**

PIEN couples a frozen pure-convolution ConvNeXt-Tiny frontend, a Dirichlet
evidence readout, and a novelty-conditioned gated diagonal recurrence. The
release supports a controlled comparison with parameter- and FLOP-matched
four-head self-attention cores under a shared multi-task training recipe.

## Scope of the result

- The most robust reported result is three-seed nested source-group
  validation: pooled out-of-fold BM-F1 is 0.7084 for PIEN versus
  0.6668/0.6597 for the two matched attention controls.
- The 190-instance fixed test is **development-exposed** and reported as
  secondary evidence.
- In the primary core-only model, the recurrent state does not enter
  classification logits directly. Its effect is mediated by the shared risk,
  predictive, actor, intent, and SADL training objectives, and by future view
  selection when the learned policy is used.
- The matched GRU and evidence-pooling contrasts bound the mechanism claim.
  The release does not claim a unique diagonal-SSM advantage, a direct
  state-to-logit causal pathway, cross-corpus generalization, AGI,
  consciousness, or emergent intent.

See `docs/evidence_audit.md` for the numerical audit and
`docs/citation_audit.md` for the manuscript citation audit.

## Release contents

```text
pien/
|-- code/
|   |-- src/pien/                  PIEN modules and training/evaluation core
|   |-- scripts/                   data, training, evaluation, CV, and profiling
|   `-- requirements.txt
|-- checkpoints/pien/              five primary core-only PIEN checkpoints
|-- data/manifests/
|   |-- factor_manifest.csv        reconstructed condition strata and source groups
|   |-- manifest_all.csv           identical loader-compatible manifest
|   |-- factor_mapping_audit.json  rule audit and boundary statistics
|   `-- nested_source_group_cv_manifest.json
|-- results/pien/                  primary bootstrap, nested CV, ablations,
|                                  matched GRU, fixed-action, AffectNet, and profile JSON
|-- figures/                       architecture, main results, graphical abstract
|-- tests/smoke_test.py            manifest, checkpoint, and profile consistency test
`-- docs/                          evidence, citation, provenance, and release notes
```

The release does not redistribute the facial images. Download them from:

- Google Drive training set:
  https://drive.google.com/file/d/1ZcVy0gQ59Sw704AxI2s99ZuSg5h4O38M/view
- Google Drive independent multi-label test set:
  https://drive.google.com/file/d/1oQP91wG6OMKK5C9Cob-4iYVCpDuTXUQZ/view
- Zenodo permanent archive:
  https://doi.org/10.5281/zenodo.23252243

The PIEN experiments use only the seven-class training release. The
173-instance multi-label test artifact is not used.

## Environment

Tested with Python 3.10+, PyTorch 2.x, torchvision, scikit-learn,
scikit-image dependencies, and an RTX 4090/5090. Install:

```bash
cd pien
python -m pip install -r code/requirements.txt
```

CUDA is required for the reported training and profiling commands; CPU
evaluation is possible after feature extraction.

Verify the release structure and all five core-only checkpoints on CPU:

```bash
python tests/smoke_test.py
sha256sum -c SHA256SUMS.txt   # Linux/macOS
```

## Prepare the CC-FER data

Extract the Google Drive/Zenodo training archive so that the repository finds
images at:

```text
pien/data/extracted/main/data_aligned/
  angry/          disgust/       fear/
  happy/          natural/       sad/       surprise/
```

The released `data/manifests/manifest_all.csv` supplies the cleaned
1,283-source-group split and the reconstructed dark, bright, blur
(`lowres` code token), and standard strata. The nominal `lowres` generator
regime uses Gaussian blur; it is not a saved physical low-resolution label.

AffectNet pretraining requires users to obtain AffectNet under its own terms
and place the eight-class data under `data/affectnet8/`.

## Main reproduction pipeline

Run from the `pien/` directory.

```bash
# 1. Pure-convolution ImageNet features
python code/scripts/00_extract_convnext.py

# 2. AffectNet ConvNeXt-Tiny pretraining and CC-FER feature extraction
python code/scripts/03_pretrain_affectnet.py \
  --dataset-root data/affectnet8 --epochs 5
python code/scripts/04_extract_ccfer_affectnet_features.py

# 3. Core-only PIEN, seed 0
python code/scripts/01_train_pien.py \
  --variant pien --seed 0 --epochs 30 \
  --feature-set affectnet --no-state-residual --no-stop \
  --tag pien_core_seed0

# Parameter-matched attention
python code/scripts/01_train_pien.py \
  --variant transformer_matched --seed 0 --epochs 30 \
  --feature-set affectnet --no-state-residual --no-stop \
  --tag tm_param_seed0

# FLOP-matched attention
python code/scripts/01_train_pien.py \
  --variant transformer_flop_matched --seed 0 --epochs 30 \
  --feature-set affectnet --no-state-residual --no-stop \
  --tag tm_flop_seed0

# Validation evaluation
python code/scripts/02_eval_pien.py \
  --tag pien_core_seed0 --split val --feature-set affectnet
```

Test evaluation is deliberately guarded:

```bash
python code/scripts/02_eval_pien.py \
  --tag pien_core_seed0 --split test --unlock-test --feature-set affectnet
```

Use `--unlock-test` only after the configuration is frozen.

## Released core-only PIEN checkpoints

| Tag | Seed | Role | Core parameters |
|---|---:|---|---:|
| `pien_aff_v1_seed0` | 0 | primary core-only PIEN | 815,526 |
| `pien_aff_final_seed1` | 1 | primary core-only PIEN | 815,526 |
| `pien_aff_final_seed2` | 2 | primary core-only PIEN | 815,526 |
| `pien_aff_final_seed3` | 3 | primary core-only PIEN | 815,526 |
| `pien_aff_final_seed4` | 4 | primary core-only PIEN | 815,526 |

The five checkpoints use `use_state_residual=False` and `use_stop=False`.
Transformer controls are regenerated from the included scripts; they are
capacity/compute matched under the shared PIEN training recipe and were not
independently tuned with an equal search budget.

## Nested source-group validation

The nested-CV commands are numbered `23_`--`44_` under `code/scripts/`.
They use source-group-disjoint inner/outer splits, select the epoch only on
inner validation, and evaluate each outer fold once. The already executed
three-seed summary and full fold manifest are in `results/pien/` and
`data/manifests/`.

## Profiling

```bash
python code/scripts/08_profile_architectures.py
python code/scripts/12_profile_end_to_end.py
```

`12_profile_end_to_end.py` records event-timed latency and measured
wall-clock throughput. For batch 16, `episodes_per_second` now multiplies
completed batches by 16; batch latency, amortized latency, and throughput
must not be interchanged.

## License and citation

The code is released under the repository's MIT License. The dataset is
archived separately under its Zenodo license. Citation metadata is in
`CITATION.cff`; data provenance and governance notes are in
`DATA_PROVENANCE.md`.
