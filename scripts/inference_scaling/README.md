# Inference-time scaling study

Scripts behind `docs/inference-time-scaling-2026-12-05.md`. Run them from the
repository root with the project environment. Inputs and outputs live under
`outputs/inference_scaling/`:

| Folder | Content |
|---|---|
| `pack/` | compact inputs written by `pack_for_cloud.py` (fine-tuned tails, KRR heads, 224x224 tensors) |
| `cache/` | descriptors written by `its_extract.py` (`desc/<set>__<view><tag>__<model>.npy`) |
| `results/` | metric tables, per-image errors and the Pareto figure |
| `submission_518_84p/` | fixed 518 px submission written by `build_submission.py` |

## Files

| File | Purpose |
|---|---|
| `pack_for_cloud.py` | pack checkpoints and images into files below 400 MB; checks the shared trunk bit by bit |
| `its_lib.py` | metrics, pack reader, shared-trunk encoder, TTA views, KRR maths |
| `its_head.py` | localisation heads on one similarity matrix (KRR variants, top-k, cluster vote, ...) and confidence signals |
| `its_eval.py` | `Study`: scores any pipeline (models x views x resolution x head) on every protocol |
| `its_extract.py` | caches descriptors; one trunk pass serves all three models |
| `its_verify_shared.py` | shared-trunk outputs vs the three stand-alone checkpoints |
| `bench_cpu.py` | load, stage, batch/thread and precision timings |
| `run_phase2.py`, `run_cv_tag.py`, `run_heads_starter.py` | head ablations and training-photo cross-validation |
| `run_matrix.py`, `run_multires.py`, `run_late.py` | ensembles, TTA, resolution scaling |
| `run_phase5.py`, `run_phase6.py`, `run_rerank.py`, `run_starter_bank.py` | confidence and adaptive compute, spatial priors, local re-ranking, starter-photo bank (analysis only) |
| `run_candidates.py`, `make_pareto.py`, `make_report.py` | final comparison, figure and report tables |
| `build_submission.py`, `submission/` | assemble the candidate submission from the contrastive checkpoint |

Descriptor tags: no tag = FP32 at 224 px, `@bf16` = bfloat16 autocast,
`@r322` / `@r448` = input enlarged inside the model before encoding.

The `starter_cv` protocol in `its_eval.py` and `run_starter_bank.py` add the
course starter photos to the reference bank for analysis only. The candidate
submission never does.

## Final 518 px model and TTA comparison

The submission uses one unaugmented query. It enlarges each 224 px input to
518 px, keeps the best view per source and averages two votes: the strongest
40 m neighborhood among the top 20 sources and the five highest similarities.
Panoramas and phone photos have equal weight. The inference files match
`main` at `ed0da2d`.

Use the original 583-source manifest (the first 583 data rows of the 607-row
release, with the header) for both training and packing. Use a separate data
copy if working with the full release. The contrastive checkpoint must match
the pack in view order and GPS coordinates. With the original pack already
available, only the last command is needed.

    python scripts/finetune.py --prepare --loss contrastive --yaw-count 16 --out outputs/contrastive_48
    python scripts/finetune.py --loss contrastive --yaw-count 16 --out outputs/contrastive_48
    python scripts/inference_scaling/pack_for_cloud.py --stages training_views
    python scripts/inference_scaling/build_submission.py

The builder encodes 84 panoramas x 48 views plus 499 photos and writes
`model.py`, `preprocess.py` and `model.pth` to the output folder. The course
runner may also supply the weights as `model.pt`.

### Optional query augmentation

Use a complete study pack (including weights and evaluation sets) and a fresh
descriptor cache for this encoder. The commands below compare the original
query with original + horizontal flip. Add other view names from `TTA_SETS`
to the second command to evaluate more combinations. The matrix skips
combinations whose descriptors are absent.

    python scripts/inference_scaling/its_extract.py --models contrastive --resolution 518 --sets train --views orig --no-local
    python scripts/inference_scaling/its_extract.py --models contrastive --resolution 518 --sets 2026 2025 starter --views orig hflip --no-local
    python scripts/inference_scaling/run_matrix.py tta_518

The study averages query descriptors and normalizes the result before voting.
All runs use the same team-only reference bank. Study descriptors are FP32,
while the submission stores its reference bank in FP16. Results go to
`outputs/inference_scaling/results/matrix/tta_518.csv`.
