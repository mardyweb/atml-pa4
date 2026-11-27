# ATML PA4 (EE-5102 / CS-6304, Fall 2026)

Code and machine-readable results for Programming Assignment 4.

| Task | Notebook | Results |
|---|---|---|
| 1. Model compression (pruning and quantization of `Qwen/Qwen2.5-1.5B`) | `task1_compression.ipynb` | `results/task1/` |

## Reproduce Task 1

1. Open `task1_compression.ipynb` in Google Colab and select a GPU runtime (developed for L4 or A100; a T4 also works but is slower).
2. Run all cells top to bottom. The first cell mounts Google Drive, clones the course data repository
   `atml-pa4-datasets`, installs its pinned requirements, and runs `python scripts/setup_data.py --public`
   followed by `python scripts/check_setup.py`.
3. Outputs are written to `MyDrive/atml_pa4/task1_out/` and zipped to `task1_out.zip`. The contents of that
   folder are committed here as `results/task1/`.

Notes:

- Every finished condition is cached as `conditions/<name>.json` (metrics) and `conditions/<name>.npz`
  (per-window NLL and per-example HellaSwag candidate scores). Re-running resumes from the cache.
  Delete a condition's two files to recompute it.
- Set `SMOKE = True` in the configuration cell for a short end-to-end check on tiny subsets. Smoke outputs go
  to a separate folder and are not reportable.
- Without Google Drive, set `USE_DRIVE = False`; outputs then go to `./atml_pa4_work/`.

## Conditions

| Name | Step | Description |
|---|---|---|
| `fp16` | 1 | Unchanged FP16 baseline |
| `magnitude_25/50/75` | P1 | Per-output-row magnitude pruning |
| `wanda_25/50/75` | P2 | Wanda, same masking convention and zero budget |
| `owl_50/75` | P3 | Wanda with block-level sparsities from OWL outlier ratios (hyperparameters chosen on the dev set) |
| `wanda24_50` | 8 | 2:4 structured mask from Wanda scores |
| `rtn_int8/4/3` | Q1 | Group-wise asymmetric round-to-nearest quantization, group size 128 |
| `awq_int8/4/3` | Q2 | AWQ-style activation-aware channel scaling, then the Q1 quantizer |
| `mixed_int4/3` | Q3 | Block-level mixed precision within the Q2 INT4 / INT3 packed-byte budgets |

## Output files (`results/task1/`)

- `config_env.json`: all hyperparameters, checkpoint revision, library versions, device, precision, attention backend
- `local_source_revisions.json`, `selection_ids.json`: dataset and model commit hashes, selected rows and windows
- `conditions/`: per-condition metrics, storage, latency, per-projection and per-block diagnostics, per-example scores
- `tables/`: quality, resources, budget checks, bootstrap intervals, dev-set selection, Q3 allocation (CSV)
- `figures/`: all figures as PDF and PNG
- `p3_selection.json`, `q3_sensitivity_allocation.json`, `qualitative_cases.json`, `sparse_kernel_check.json`

## Environment

`transformers==4.57.1`, `huggingface_hub==0.36.2`, `datasets>=3,<5` (the course data repository's
`requirements-public.txt`), plus the PyTorch build that ships with the Colab GPU runtime. See `requirements.txt`.
The exact versions used for the reported run are recorded in `results/task1/config_env.json`.

## Attribution

- Data selections and preparation script: course repository `atml-pa4-datasets`.
- Methods are implemented from the papers: Wanda (Sun et al., 2024), AWQ (Lin et al., 2024), OWL (Yin et al., 2024).
  The block-sequential calibration loop and the structure of the AWQ scale search follow the public reference
  implementations (`locuslab/wanda`, `mit-han-lab/llm-awq`, `luuyin/OWL`). No code was copied from them.
- HellaSwag prompt formatting and `acc_norm` follow the `hellaswag` task (version 1.0) of
  `EleutherAI/lm-evaluation-harness`, reimplemented in the notebook.
- Coding assistance from an LLM was used, as permitted by the assignment. The report text is my own.
