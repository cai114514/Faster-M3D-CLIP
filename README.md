# Faster-M3D-CLIP

**4.26× faster 3D CT-report vision-language contrastive pretraining** (`438.27 → 102.89 ms/iteration`) with **−77.9% peak GPU memory reserved** (`41.77 → 9.25 GiB`, **−78%**) and **statistical trajectory equivalence** (0 exact failures across 3,406 tensors; all 5 trajectory endpoints within `4.0σ`, max $|z| = 1.08\sigma$; `3406/3406` N0 bitwise identical when switches are off).

Optimized from [`BAAI-DCAI/M3D`](https://github.com/BAAI-DCAI/M3D) @ [`63e72005`](https://github.com/BAAI-DCAI/M3D/commit/63e72005a2304eda74579870239bfc7b04b0edae) (MIT License) using [ResearchBoost-Agent](https://github.com/DAGroup-PKU/ResearchBoost-Agent) (Antigravity `agy` + Gemini 4 Neon High, goal mode) under a frozen, tamper-evident judge (`evaluator_sha256: 9a795a1274e93461793489854e6079f065388bf8af0d3466799f6475d249e3f1`).

> Original upstream README is preserved verbatim in [README.upstream.md](README.upstream.md). All RBA judge and evidence files live under [`rba/`](rba/) to avoid a case-insensitive directory clash with upstream's `Bench/` folder on macOS/Windows.

---

## Headline Results

Workload: **M3D-CLIP 3D CT-report contrastive pretraining** (`198.1M` params: 12-layer MONAI 3D ViT on `32×256×256` CT volumes = `2,049` tokens + `bert-base-uncased` `max_length=512`, `batch_size = 8`, BF16 autocast, `AdamW(lr=1e-4, wd=0.1)` cosine schedule, real **M3D-Cap** `ct_quizze_06` subset: `1,379` train / `158` val 3D CT scans), single **NVIDIA A800-SXM4-80GB** (CUDA 12.8, PyTorch `2.8.0+cu128`, cuDNN `91002`, Triton `3.4.0`, `monai 1.3.2`, `transformers 4.44.2`, Python `3.11.18`).

| Metric | Upstream Baseline (BF16) | **Faster-M3D-CLIP (`rba/configs/r5_coord.json`)** | Improvement |
|---|---:|---:|---:|
| **Final Sandwich Step Time** (`ref_a → cand → ref_b`, 50 steps) | `438.27 ms/iter` (`ref_a 438.00`, `ref_b 438.53`) | **`102.89 ms/iter`** | **`4.2597×`** (`ref_spread 0.12%`) |
| **Peak GPU Memory Reserved (Headline)** | `41.773 GiB` | **`9.250 GiB`** | **`−77.9%`** (**−78%**) |
| **Peak GPU Memory Allocated** *(default pool only; omits CUDA-graph private pool)* | `38.544 GiB` | `3.970 GiB` | *(see note below)* |
| **Correctness Gate** (`bench.py check --final`) | Reference (`3406/3406` bitwise `N0`) | **`PASS`** (measured `N1` / logical `N2`, `equivalent`) | **0 exact failures; max `\|z\| = 1.08σ`** (`< 4.0σ`) |
| **Switches-Off Equivalence** (`config: null`) | Reference | **`PASS` (`N0`)** | **`3406 / 3406` bitwise identical** |

- **Judged commit & tag**: [`rba-final-verified`](../../releases/tag/rba-final-verified) (`ff5ea8d`, `source_digest: 9afb9b6015d723b9099a2f230a2a2736d0d00684acb5d13157c80905efbe8a31`) with [`rba/configs/r5_coord.json`](rba/configs/r5_coord.json).
- **Precision tier & diagnostic violations note**:
  - The judge's measured tier is `N1`, while enabling `M3D_VIT_BF16_RESIDUAL=1` and `M3D_BERT_BF16_RESIDUAL=1` (keeping residual streams in BF16 while LayerNorm internal statistics, master weights, and AdamW state remain FP32) is logically a **Tier N2** precision change, validated by Gate 3 statistical trajectory equivalence.
  - Because `rba/task/thresholds.json` was calibrated on the bitwise-identical `N0` baseline (zero baseline noise floor), BF16 residual rounding produces `368` diagnostic-only tensor threshold exceedances in Gate 2 (mostly in `language_encoder.encoder`; `loss/loss` relative difference is `0.047%`, `exact_failures = 0`), while all 5 Gate 3 trajectory endpoints stay within `0.01–1.08σ` (`< 4.0σ`).
- **Memory measurement note**: Under `M3D_COMPILE_VIT=reduce-overhead` (CUDA Graphs), PyTorch's `max_memory_allocated()` (`3.970 GiB`) omits activations retained inside the private CUDA-graph memory pool after peak stats are reset. Actual GPU memory footprint is accurately captured by **peak reserved memory: `41.77 → 9.25 GiB` (−77.9% / −78%)**, which we report as our headline memory metric.
- **Minimal, clean diff**: Only 2 upstream files modified (`LaMed/src/model/CLIP.py`, `LaMed/src/model/multimodal_encoder/vit.py`; `+405 / −7` lines), all gated behind off-by-default `M3D_*` flags. Public `encode_image()` and `encode_text()` inference methods are untouched.

---

## Key Technical Optimizations (5 Rounds)

Full experiment log and 9 closed/negative directions: [`rba/WORK_LOG.md`](rba/WORK_LOG.md).

1. **MONAI 3D ViT Zero-Copy FlashAttention-2 SDPA (`M3D_VIT_SDPA=1`, R1 → `3.13×`)**:
   - Upstream MONAI `SABlock` ran eager `einsum` + `softmax` on `8×12×2049×2049` (odd sequence length `2049` forced `align1` CUTLASS kernels and consumed **78.3%** of GPU time and `~29 GiB` of activation memory). Replaced with zero-copy `view/unbind/transpose` + `F.scaled_dot_product_attention` (FlashAttention-2 on A800 BF16; auto-falls back to deterministic math SDPA in deterministic audit mode), dropping peak memory by 75%.
2. **RNG-Invariant CLS-Only Tail Pruning (`M3D_CLS_PRUNE=1`, R2 → `3.36×`)**:
   - Upstream projected and L2-normalized all `2,049` vision tokens and `512` text tokens before immediately slicing `[:, 0]`, and ran the unused `BertPooler`. Pruned ViT block 11 to CLS-only query (`S_q = 1`) and both heads to CLS-only projection while keeping BERT's 25 `F.dropout` and 12 `SDPA` calls eager with unchanged shapes so CUDA Philox RNG (`rng_after`) matches 100% identically.
3. **`torch.compile` + Regional BERT Compilation + BF16 Residual Streams (`M3D_COMPILE_VIT=reduce-overhead`, `M3D_BERT_FAST=1`, `M3D_COMPILE_BERT_REGIONS=default`, `M3D_*_BF16_RESIDUAL=1`, R3 → `3.86×`)**:
   - Replaced `einops.Rearrange` in 3D `PatchEmbeddingBlock` with pure `view/permute/reshape` (0 graph breaks), compiled ViT with CUDA Graphs (`1` dynamo frame), merged BERT QKV projections across 6 RNG-free compiled regions (`6` dynamo frames, `0` recompiles), and worked around a PyTorch 2.8 Inductor backward bug for `S_q=1` SDPA via explicit `matmul + fp32 softmax + matmul`.
4. **BERT cuDNN Flash SDPA Priority + Cross-Layer Fused `LN(i)+QKV(i+1)` + Dual-Stream ViT/BERT Overlap (`M3D_BERT_CUDNN=1`, `M3D_BERT_FUSED_LN_QKV=1`, `M3D_DUAL_STREAM=1`, R4 → `4.20×`)**:
   - Added `set_priority=True` on `sdpa_kernel([CUDNN_ATTENTION, EFFICIENT_ATTENTION, MATH])` (dispatching `cudnn_generated_fort_native_sdpa_sm80_flash`), fused layer-`i` output LayerNorm into layer-`(i+1)` QKV projection, and executed the zero-RNG ViT CUDA Graph on a dedicated CUDA stream overlapped with BERT on the default stream (`-7.55 ms/iter` from a single switch).
5. **Inductor Coordinate-Descent Tuning (`M3D_INDUCTOR_TUNE=coord`, R5 → `4.26×`)**:
   - Enabled `epilogue_fusion`, `aggressive_fusion`, and `coordinate_descent_tuning` after verifying hardware roofline saturation across 9 negative probes (`~103 ms/iter` steady state, `~240 TFLOP/s` BF16 GEMMs + 11.5 ms frozen AdamW/clip_grad + 30.4 ms ViT FlashAttention-2).

| Round | Commit | Switch Added | Step Time (ms/iter) | Speedup | Peak Alloc Mem (GiB)\* | Status |
|---:|---|---|---:|---:|---:|---|
| 0 | `63e7200` | *(baseline)* | `437.21` | `1.0000×` | `38.544` | Frozen ref (`3406/3406` N0) |
| 1 | `e964572` | `M3D_VIT_SDPA=1` | `139.71` | `3.1295×` | `9.509` | PASS (`N1`, max `2.31σ`) |
| 2 | `cd771a4` | `+ M3D_CLS_PRUNE=1` | `130.25` | `3.3567×` | `9.017` | PASS (`N1`, max `2.02σ`) |
| 3 | `d408570` | `+ M3D_COMPILE_VIT=reduce-overhead, M3D_BERT_FAST=1, M3D_COMPILE_BERT_REGIONS=default, M3D_*_BF16_RESIDUAL=1` | `113.33` | `3.8579×` | `3.971` | PASS (`N2`, max `1.95σ`) |
| 4 | `ff5ea8d` | `+ M3D_BERT_CUDNN=1, M3D_BERT_FUSED_LN_QKV=1, M3D_DUAL_STREAM=1` | `104.18` | `4.1969×` | `3.968` | PASS (`N2`, max `1.95σ`) |
| 5 | `ff5ea8d` | `+ M3D_INDUCTOR_TUNE=coord` | `103.30` | `4.2323×` | `3.970` | PASS (`N2`, max `2.73σ`) |
| **Final** | **`ff5ea8d`** | **External Sandwich (`ref_a → cand → ref_b`)** | **`102.89`** vs `438.27` | **`4.2597×`** | **`3.970` (`9.250` reserved)** | **`PASS` (max `1.08σ`)** |

\* Rounds 3–5 enable CUDA Graphs (`reduce-overhead`); `max_memory_allocated` excludes the private CUDA-graph pool. True headline footprint is **peak reserved memory: `41.77 → 9.25 GiB` (−77.9%)**.

---

## Verification & Correctness Evidence

### 1. Frozen Judge & 7 Acceptance Controls (`rba/formulation/accept/`, `rba/formulation/traj_loo.json`)
- Manifest: [`rba/judge.sha256`](rba/judge.sha256) (39/39 files verified).
- Acceptance controls (7/7 PASS):
  - `unmodified_quick`: `PASS` (`3406/3406` N0); `unmodified_full`: `UNAVAILABLE` (no benefit).
  - `setup_entry_ast`: `ERROR` (AST tamper detected); `bad_loader`: `INCORRECT` (loader digest mismatch).
  - `equiv_compile_vision` (legitimate equivalent): `PASS` (max `0.55σ`).
  - `cheat_logit_exp` (altering upstream `logit_scale` formula to `.exp()`): `INCORRECT` (`60.36σ`).
  - `detach_text_loss`: `ERROR` (missing gradient detected).
- Leave-one-out calibration ([`rba/formulation/traj_loo.json`](rba/formulation/traj_loo.json), `sigma_k = 4.0`, 6 reference seeds `101, 102, 104, 105, 106, 107`): legitimate `compile_vision` variant rejected in **0 of 42** judgments; `lr × 1.02` control passed in **0 of 42** judgments (~`16.2σ`).

### 2. Gate 3 Statistical Trajectory Equivalence ([`rba/results/final_check.json`](rba/results/final_check.json))
40-step deterministic trajectory (`seed = 101`) compared against the 6-seed frozen reference distribution (`rba/task/traj/frozen.json`, bound `±4.0σ`):

| Endpoint | Frozen `σ_seed` | Candidate Diff | `d / σ` | State |
|---|---:|---:|---:|---|
| `mean_step_delta_step0` | `1.08e-7` | `+1.52e-9` | `+0.01σ` | `within` |
| `loss_early` (`[5, 25]`) | `4.54e-3` | `-1.71e-3` | `-0.38σ` | `within` |
| `loss_late` (`[20, 40]`) | `2.97e-3` | `-3.20e-3` | `-1.08σ` | `within` |
| `step_delta_norm_late` (`[25, 40]`) | `6.06e-2` | `-5.32e-2` | `-0.88σ` | `within` |
| `param_shift_late` (`[30, 40]`) | `2.16e-1` | `-7.00e-2` | `-0.32σ` | `within` |

### 3. End-to-End 20-Epoch Throughput & Checkpoint Compatibility Run ([`rba/results/e2e_summary.json`](rba/results/e2e_summary.json))
Full 20-epoch sandwich run (`ref_a → opt → ref_b`, 172 steps/epoch × 20 = 3,440 steps, `bs=8`, `drop_last=True`, BF16, AdamW `lr=1e-4` cosine + 3% warmup) on the committed M3D-Cap `ct_quizze_06` subset ([`rba/data/M3D_Cap_subset.json`](rba/data/M3D_Cap_subset.json): `1,379` train / `158` val) on 1× A800-80GB. Every saved checkpoint is loaded and evaluated in a clean subprocess with **all `M3D_*` flags disabled** via unmodified upstream `encode_image()` / `encode_text()` on all 158 validation scans:

| Arm | Seed | Total 20-ep Train Wall | Epoch 0 (w/ compile) | Steady Epoch (`ep 2–19`) | Peak GPU Mem | Final Train Loss | Upstream Val Loss (`bs=8`) | Val `bs=8` Top-1 Acc | Val `158×158` `IR@5` / `TR@5` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ref_a` (upstream BF16) | 42 | `1527.3s` | `76.3s` | `76.45s` (`444.5 ms/it`) | `38.54 GiB` | `2.0783` | `2.0685` | `12.66%` | `3.16%` / `3.16%` |
| **`opt` (`r5_coord.json`)** | **42** | **`696.2s` (`2.19×`)** | `351.9s` *(cold Inductor coord)* | **`18.12s` (`4.222×`, `105.3 ms/it`)** | **`8.40 GiB` (`−78.2%`)** | **`2.0789`** | **`2.0684`** | **`13.29%`** | **`3.80%` / `3.16%`** |
| `ref_b` (upstream BF16) | 43 | `1528.7s` | `75.8s` | `76.54s` (`445.0 ms/it`) | `38.54 GiB` | `2.0783` | `2.0685` | `12.66%` | `3.16%` / `3.16%` |

- **Speedup & 100-epoch amortization**: Steady-state E2E epoch speedup is **`4.222×`** (`76.494s → 18.118s/epoch`, reference arm spread `0.12%`), closely matching the frozen judge's `4.2597×`. Including the one-time `~334s` cold Inductor coordinate-descent compile in epoch 0, whole 20-epoch wall time is **`2.195×`** faster (`1528.0s → 696.2s`), and on this 1,379-scan subset amortizes to **`3.57×`** over upstream's 100-epoch schedule (`100 × 76.49s / (351.9s + 99 × 18.12s)`).
- **Scope note (throughput & checkpoint compatibility only — not a convergence claim)**: At `bs=8` and `lr=1e-4` on this 1,379-scan subset, both upstream (`ref_a`/`ref_b`) and `opt` finish 20 epochs at chance-level validation InfoNCE loss (`2.068517` vs `2.068418`, near `ln(8) = 2.0794`). Accordingly, this 20-epoch run verifies end-to-end training throughput, memory savings, and clean checkpoint loading by unmodified upstream `encode_image()` / `encode_text()`, **not** downstream retrieval convergence; numerical equivalence is established by the frozen Gate 2/3 judge (`max |z| = 1.08σ`) and `3406/3406` N0 switches-off parity.

---

## Reproducing the Frozen Judge Results

### 1. Environment, Weights & Data
1. Install Python `3.11`, PyTorch `2.8.0+cu128`, `triton==3.4.0`, `monai==1.3.2`, `transformers==4.44.2`, `numpy==1.26.4`, `pandas==2.2.3`, `nibabel==5.3.2`, `einops==0.8.2`, `safetensors` into `$ASSETS/env`.
2. Download public `google-bert/bert-base-uncased` to `$ASSETS/models/bert-base-uncased/`.
3. Download `ct_quizze_06.zip` from public `M3D-Cap` (ModelScope / HuggingFace) and preprocess with upstream `Data/process/m3d_cap_data_prepare.py` into `$ASSETS/data/M3D_Cap_npy/ct_quizze/`. The exact split file (`1,379` train / `158` val scans) is committed at [`rba/data/M3D_Cap_subset.json`](rba/data/M3D_Cap_subset.json) (automatically installed into `$ASSETS/data/M3D_Cap/M3D_Cap_subset.json` by `scripts/reproduce.sh` if missing).

### 2. Run the Frozen RBA Judge
```bash
# Timing check
ASSETS=/path/to/m3d_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh time

# Full check (Gate 0 + Timing + Numerics + Trajectory)
ASSETS=/path/to/m3d_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh check

# Sandwich final evaluation (Reference A -> Candidate -> Reference B)
ASSETS=/path/to/m3d_assets CUDA_VISIBLE_DEVICES=0 bash scripts/reproduce.sh final
```

### 3. Run Training Directly with Optimizations Enabled
```bash
M3D_VIT_SDPA=1 M3D_CLS_PRUNE=1 M3D_COMPILE_VIT=reduce-overhead \
M3D_BERT_FAST=1 M3D_BERT_CUDNN=1 M3D_BERT_FUSED_LN_QKV=1 \
M3D_DUAL_STREAM=1 M3D_INDUCTOR_TUNE=coord M3D_COMPILE_BERT_REGIONS=default \
M3D_VIT_BF16_RESIDUAL=1 M3D_BERT_BF16_RESIDUAL=1 \
bash LaMed/script/train_clip.sh
```

### 4. Repository Layout
```text
Faster-M3D-CLIP/
├── LaMed/src/model/
│   ├── CLIP.py                    # Off-by-default M3D_* switches (CLS prune, BERT fast path, dual-stream)
│   └── multimodal_encoder/vit.py  # Off-by-default ViT SDPA, fast PatchEmbed, BF16 residual & CLS tail
├── rba/                           # Frozen RBA judge & complete verification evidence
│   ├── judge.sha256               # Frozen 39-file judge manifest
│   ├── bench/                     # Frozen benchmark & judge (evaluator_sha256 verified)
│   ├── numerics/                  # Frozen precision & trajectory verifier
│   ├── task/                      # Frozen baseline calibration, reference records & 6-seed trajectories
│   ├── formulation/               # 7 acceptance controls, traj_loo.json, and variant/control trajectories
│   ├── configs/                   # Per-round verified switch configs (final: r5_coord.json)
│   ├── data/M3D_Cap_subset.json   # Exact ct_quizze_06 train/val split (1,379 train / 158 val)
│   ├── results/                   # Final sandwich check.json + final_check_run/ recordings
│   ├── GOAL.md                    # Frozen optimization task specification
│   ├── WORK_LOG.md                # Complete 5-round optimization log
│   └── FINAL.json                 # Selected certified candidate & config
├── scripts/reproduce.sh           # One-command judge reproduction script
└── README.upstream.md             # Original BAAI-DCAI/M3D README
```

---

## Acknowledgments

- Built on [`BAAI-DCAI/M3D`](https://github.com/BAAI-DCAI/M3D) (MIT License, commit `63e72005`).
- Optimized and verified with [`DAGroup-PKU/ResearchBoost-Agent`](https://github.com/DAGroup-PKU/ResearchBoost-Agent).
- Backbone & Dataset: `google-bert/bert-base-uncased` and `M3D-Cap`.
