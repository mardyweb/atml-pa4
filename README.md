# ATML PA4 (EE-5102 / CS-6304, Fall 2026)

Code and machine-readable results for Programming Assignment 4.

| Task | Notebook | Results |
|---|---|---|
| 1. Model compression (pruning and quantization of `Qwen/Qwen2.5-1.5B`) | `task1_compression.ipynb` | `results/task1/` |
| 2. Attention and memory (exact attention operators, MQAR, KV-cache compression of `Qwen/Qwen2.5-1.5B-Instruct`) | `task2_attention_memory.ipynb` | `results/task2/` |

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

## Reproduce Task 2

1. Open `task2_attention_memory.ipynb` in Google Colab and select a GPU runtime (L4 or A100; a T4 also works).
2. Run all cells top to bottom. The first cell mounts Google Drive, clones `atml-pa4-datasets`, installs its pinned
   requirements, and runs `python scripts/setup_data.py --public`, `python scripts/mqar_generator.py` and
   `python scripts/validate_assets.py`.
3. Outputs are written to `MyDrive/atml_pa4/task2_out/` and zipped to `task2_out_results.zip` (model checkpoints
   stay in `task2_out/partB/checkpoints/` and are not zipped). The zip contents are committed here as `results/task2/`.

Notes:

- The three parts are independent: `RUN_A, RUN_B, RUN_C` in the configuration cell switch each one on or off.
- Results are cached: Part A in `partA/results.json`, every MQAR run in `partB/runs/<run>_s<seed>.json`, every
  retrieval prompt as one line of `partC/per_prompt.jsonl`. Re-running resumes; delete a file to recompute it.
- The first Part B run generates the MQAR training streams with the course generator and caches them in
  `MyDrive/atml_pa4/mqar_cache/`.
- `SMOKE = True` runs tiny settings end to end. Smoke outputs go to a separate folder and are not reportable.

## Task 2 runs

| Name | Step | Description |
|---|---|---|
| dense, tiled, SDPA operators | A1 to A3 | B=2, H=4, d=64, L in {256, ..., 8192}, FP32 and FP16; errors and gradients against the dense FP32 reference, forward and forward+backward latency, peak memory, forced SDPA backends |
| `dense_K4/8/16_mixed`, `dense_K16_near` | B1 | Dense causal attention; each dense model is also tested with the W=64 mask applied at test time only |
| `window_K4/8/16_near`, `window_K16_mixed` | B1 | Causal sliding window, W=64 |
| `linear_K4/8/16_mixed` | B2 | Causal ELU+1 linear attention |
| `dilated_K4_mixed`, `dilated_K16_mixed` | B2 | Two local heads (W=64) and two dilated heads (offsets 0, 4, ..., 252) per block |
| `gated_linear_K16_mixed` | B3 | Linear attention with a learned per-head write gate on the state update |
| `fp16` | C1 | Unchanged FP16 cache (reference), validated against the full forward pass |
| `sink_recent`, `question_aware` | C2 | FP16 eviction at the matched INT4 byte budget: 8 sink + 64 recent positions, then most recent or highest question-attention positions |
| `int4_token`, `int4_channel` | C3 | INT4, group size 64: token-wise K and V; channel-wise K with token-wise V (the budget reference) |
| `hybrid` | C4 | Question-aware FP16 positions plus channel-wise-K/token-wise-V INT2 for the rest, same budget |

Every MQAR run uses the fixed protocol of the manual (AdamW, peak LR 8e-4, weight decay 0.01, batch 32, 4,500 updates,
200 warmup updates, linear decay to 15%, gradient clipping 1.0) and seeds 6304, 6305, 6306. Choices the manual leaves
open are recorded in `config_env.json` (PyTorch default AdamW betas and layer initialization, output head shared with
the token embedding matrix).

## Output files (`results/task2/`)

- `config_env.json`, `local_source_revisions.json`: all hyperparameters, library versions, device, SDPA flags, commit hashes
- `partA/results.json`: operator errors, gradients, benchmarks, SDPA backends, tile sweep, edge cases
- `partB/runs/`: per run and seed, training and development curves, final-test results per regime and per distance
- `partB/test_set_checks.json`, `partB/b3_preregistration.json`, `partB/b3_report.json`, `partB/inference_sweep.json`
- `partC/c1_validation.json`, `partC/per_prompt.jsonl`, `partC/packed_benchmark.json`, `partC/qualitative_cases.json`, `partC/model_info.json`
- `tables/`: all tables as CSV (`partA_*`, `partB_*`, `partC_*`)
- `figures/`: all figures as PDF and PNG (`fig_a_*`, `fig_b_*`, `fig_c_*`)

## Task 1 conditions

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
The exact versions used for the reported runs are recorded in `results/task1/config_env.json` and
`results/task2/config_env.json`.

## Attribution

- Data selections and preparation script: course repository `atml-pa4-datasets`.
- Methods are implemented from the papers: Wanda (Sun et al., 2024), AWQ (Lin et al., 2024), OWL (Yin et al., 2024).
  The block-sequential calibration loop and the structure of the AWQ scale search follow the public reference
  implementations (`locuslab/wanda`, `mit-han-lab/llm-awq`, `luuyin/OWL`). No code was copied from them.
- Task 2 Part A: the tiled operator implements the online-softmax recurrence of FlashAttention (Dao et al., 2022) in
  plain PyTorch. It is a readable reference, not the fused kernel; its backward pass is ordinary autograd.
- Task 2 Part B: MQAR data come from the supplied `scripts/mqar_generator.py`; the task follows Zoology (Arora et al., 2024).
  The sliding-window and dilated masks follow Longformer (Beltagy et al., 2020), linear attention follows
  Katharopoulos et al. (2020), sinusoidal positions and the shared embedding matrix follow Vaswani et al. (2017).
  All written from the papers.
- Task 2 Part C: the eviction rules are simplified versions of attention-sink plus recent-token retention and of
  SnapKV (Li et al., 2024): one position set shared by all layers and heads instead of head-specific selection.
  The grouped KV quantization layouts follow KIVI (Liu et al., 2024). No code was copied from the reference repositories.
- HellaSwag prompt formatting and `acc_norm` follow the `hellaswag` task (version 1.0) of
  `EleutherAI/lm-evaluation-harness`, reimplemented in the notebook.
- Coding assistance from an LLM was used, as permitted by the assignment. The report text is my own.
