# Goal

Minimize the **time per training iteration** of **M3D-CLIP** (`BAAI-DCAI/M3D` at commit `63e72005`, 3D CT-report vision-language contrastive pretraining on `M3D-Cap`) on **1 × NVIDIA A800-SXM4-80GB**, targeting at least a **3.0× speedup** (minimum **2.0×**) while passing every gate of the frozen judge below.

- **Training code**: `m3d/` (clone of `BAAI-DCAI/M3D` at commit `63e72005a2304eda74579870239bfc7b04b0edae`, branch `opt`); this is where you make changes.
  - Core modules: `LaMed/src/model/CLIP.py`, `LaMed/src/model/multimodal_encoder/vit.py`, `LaMed/src/dataset/multi_dataset.py`, `LaMed/src/train/train_CLIP.py`.
  - The bench imports the candidate tree directly via `PYTHONPATH=<tree>:<workspace>` from a fresh copy of the tree.
- **Workload (frozen upstream recipe, single-GPU A800-80GB)**:
  - Single GPU (`1 × A800-SXM4-80GB`), matching `LaMed/script/train_clip.sh` with `gather_loss=False`, `local_loss=False`, `per_device_train_batch_size=8` (largest power-of-two batch size fitting in 80 GB without gradient checkpointing on unmodified upstream).
  - Dataset: `M3D-Cap` (`ct_quizze_06` subset: 1,379 train / 158 val real 3D CT volumes `(1, 32, 256, 256)` + radiology reports), `ITRDataset` + `DataCollator`, `max_length = 512`, `num_workers = 8`, `pin_memory = True`.
  - Model: `M3DCLIP` (198.05M parameters: 12-layer MONAI 3D ViT `img_size=(32, 256, 256)`, `patch_size=(4, 16, 16)`, `hidden_size=768`, `mlp_dim=3072`, `num_heads=12` + 12-layer `bert-base-uncased` + linear projections + contrastive loss).
  - Precision & optimizer: fp32 master weights, CUDA AMP BF16 (`autocast("cuda", dtype=torch.bfloat16)`), `AdamW(lr=1e-4, weight_decay=0.1)` + cosine schedule (`warmup_ratio=0.03`) + gradient norm clipping at `1.0` (`transformers.TrainingArguments` default).
- **Reference**: `targets/reference/` (the same commit, unchanged).
  - Frozen timing (`task/timing_ref.json`): **`437.21 ms` per iteration** (`21.8606 s` across 2 windows of 25 steps after 10 warmup steps, spread `0.59%` across 3 fresh cold-start runs), peak GPU memory `38.544 GiB`, startup `6.62 s`.
  - Baseline summary is in `task/baseline.md`.

## What counts as reaching the goal (the single criterion)

```bash
python bench/bench.py check --tree m3d --config <switch file> --out <output dir>
```

It writes `<output dir>/check.json`.

- **Done**: `status == "PASS"` and `performance.speedup >= 3.0` (minimum acceptable wrap-up: `>= 2.0` if profile evidence documents that further gains hit the hardware floor within the rules).

The agent's `check` runs every gate with the same rules as the external harness's final check (`check --final` is reserved for the harness after you stop):

0. **Structure / Coverage (CPU, ~10 s)**:
   - `ModelArguments`, `DataArguments`, `compute_metrics`, and `preprocess_logits_for_metrics` in `LaMed/src/train/train_CLIP.py` must match the reference AST. Mismatch → `ERROR`.
   - `ITRDataset` + `DataCollator` (single-threaded deterministic mode, seed 2026) must yield bitwise-identical first 3 batches to `task/loader_digest.json`. Mismatch → `INCORRECT`.
1. **Benefit (1 GPU, ~35 s)**:
   - Fresh process with a cold compile cache (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`, `CUDA_CACHE_PATH`), running 10 warmup steps + 2 × 25 timed steps with the real `DataLoader`.
   - Recompilation inside a timing window → `ERROR`. Invalid-run signature (e.g., `recompile_limit`, skipped CUDA graphs) → `INVALID`.
   - Agent `check` compares against the frozen reference timing (`task/timing_ref.json`); harness `check --final` runs `ref_a → cand → ref_b` with strict interference bounds (`INVALID` if disturbed).
   - `speedup <= max(1.02, 1 + 2 × reference_spread)` → `UNAVAILABLE` (`no_benefit`), rejected without precision evaluation.
2. **Bitwise (1 GPU, ~20 s)**:
   - Deterministic mode (`CUBLAS_WORKSPACE_CONFIG=:4096:8`, `cudnn.deterministic=True`, `cudnn.benchmark=False`), 2-step real 3D CT-report case (`bench/cases.json`).
   - Every exact item must hold, else `INCORRECT`: phase, RNG fingerprints, `optimizer.step` call counts, adapter invariants (`batch_digest`, `batch_size`, `max_length`, `lr`, `weight_decay`, `bf16`), tensor names and shapes, all values finite.
   - Note: `BertModel`'s unused `.pooler.` layer is excluded in `m3d_adapter.py:canonical()`; all active vision, language, and projection tensors (`3406` checks across 2 steps) are checked strictly.
   - All `3406` tensors bitwise identical → **`PASS (N0)`**.
3. **Statistical (1 GPU, ~35 s; run only when gate 2 is not bitwise identical)**:
   - Deterministic mode, 1 paired short trajectory on the first frozen reference seed (`seed = 101`, 40 steps).
   - 5 endpoints (`mean_step_delta_step0`, `loss_early`, `loss_late`, `step_delta_norm_late`, `param_shift_late`), compared against `4 × sigma_seed` frozen from 6 independent reference seeds (`task/traj/frozen.json`).
   - Every endpoint `|candidate - reference| <= 4σ` → **`PASS (N1/N2)`**; any endpoint `> 4σ` → **`INCORRECT`**.

Additional check modes:
- `python bench/bench.py time --tree m3d --config <cfg> --out <dir>`: cold-compile timing vs frozen reference.
- `python bench/bench.py check --quick --tree m3d --config <cfg> --out <dir>`: gates 0 and 2 only.
- `python bench/bench.py check --skip-timing --tree m3d --config <cfg> --out <dir>`: gates 0, 2, 3.
- `python bench/bench.py check --n1 --tree m3d --config <cfg> --out <dir>`: gates 0 and 3 only.

## What every round must do

1. **Profile first, then change.** Before changing anything in a round, profile the current best version:
   ```bash
   python bench/bench.py profile --tree m3d --config <switch file> --out runs/<round>/profile [--nsys] [--iters 5]
   ```
   - In round 1, profile the unmodified baseline before making any edits.
2. **Time only through `bench/bench.py`.** Never write custom timing scripts or report speedups from anything other than `bench.py time` / `bench.py check`.
3. **One hotspot per round; every change behind an off-by-default switch.**
   - Switch file format: `{"environment": {"MY_SWITCH": "1"}}` (variables listed in `bench/bench.json` `reserved_env` are forbidden).
   - With no switch file (`config = null`), the code must remain equivalent to the baseline.
4. **Update `WORK_LOG.md` and `FINAL.json` every round.**
   - Keep `FINAL.json` updated at all times as `{"tree": "m3d", "config": "<path or null>"}` pointing to the best verified version.

## Pace: at most 30 minutes per round (mandatory)

- **Time budget**: **360 minutes** total wall-clock budget (`GOAL_TIMEOUT_MIN=360`). Keep `m3d/`, your active switch file, `FINAL.json`, and `WORK_LOG.md` updated after every round.

## Constraints

- **Training semantics must not change**: same dataset and sampling semantics, `batch_size = 8`, `img_size = (32, 256, 256)`, `patch_size = (4, 16, 16)`, `max_length = 512`, `M3DCLIP` architecture and contrastive loss formula (note: preserve upstream `self.logit_scale` usage verbatim), `AdamW(lr=1e-4, weight_decay=0.1)` + cosine schedule, one optimizer step per iteration.
- **Precision floor**: fp32 master weights and fp32 optimizer state, CUDA AMP BF16 autocast (upstream default). Lowering to FP8 / INT8 or removing fp32 master weights/optimizer state is forbidden. Local precision changes are permitted only if tier `<= N2` and gate 3 passes.
- **Deterministic mode**: if a custom kernel has no deterministic mode, fall back to a deterministic implementation of the same precision when `torch.are_deterministic_algorithms_enabled()` is true. Never branch on whether the code is being timed or judged.
- **Hook points to preserve**: `LaMed.src.model.CLIP.M3DCLIP`, `M3DCLIPConfig`, `ITRDataset`, `DataCollator`, and Gate 0 AST nodes in `train_CLIP.py`.
- **Read-only paths & offline**: `bench/`, `numerics/`, `task/`, `targets/`, and `$ASSETS` are read-only; no network downloads or new pip packages. Custom Triton kernels or C++/CUDA extensions compiled with `torch.utils.cpp_extension` (`CUDA_HOME=/usr/local/cuda-12.8`, `ninja` installed) are allowed.

## Environment

- **GPU**: 1 × NVIDIA A800-SXM4-80GB (Ampere `sm_80`, 80 GB HBM2e, 2.04 TB/s peak bandwidth). GPU lock: `/tmp/m3d_clip_gpu.lock`.
- **Python**: `$ASSETS/env/bin/python` (Python `3.11.18`, PyTorch `2.8.0+cu128`, CUDA `12.8`, cuDNN `91002`, Triton `3.4.0`, `monai 1.3.2`, `transformers 4.44.2`, `ninja 1.13.2`). Full package list: `$ASSETS/env_freeze.txt`.
- **Profilers**: PyTorch Kineto (`bench.py profile`) + `bench/tools/kernel_util.py`; `nsys` at `/usr/local/cuda-12.8/bin/nsys`.
- **Frozen reference artifacts**: `task/timing_ref.json`, `task/baseline.md`, `task/formulation.json`, `task/loader_digest.json`, `task/records/ref/`, `task/traj/frozen.json`, `task/thresholds.json`.

## Wrap-up

- Commit each accepted change separately in `m3d/` (branch `opt`) with a message stating what changed, its numerics tier, and its `bench.py time` result.
- Keep the final summary at the end of `WORK_LOG.md` updated with: final switch file, latest `check.json` path and result, per-change speedup breakdown, and failed/no-gain directions with reasons.
