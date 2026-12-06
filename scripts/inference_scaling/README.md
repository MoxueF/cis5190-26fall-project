# Inference-time scaling study

Scripts behind `docs/inference-time-scaling-2026-12-05.md`. Run them from the
repository root with the project environment. Inputs and outputs live under
`outputs/inference_scaling/`:

| Folder | Content |
|---|---|
| `pack/` | compact inputs written by `pack_for_cloud.py` (fine-tuned tails, KRR heads, 224x224 tensors) |
| `cache/` | descriptors written by `its_extract.py` (`desc/<set>__<view><tag>__<model>.npy`) |
| `results/` | metric tables, per-image errors and the Pareto figure |
| `submission/` | candidate `model.py`, `preprocess.py`, `model.pth` written by `build_submission.py` |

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

The candidate submission is built locally and never uploaded by these scripts:

    python scripts/inference_scaling/build_submission.py
