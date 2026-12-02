# M3D-CLIP Optimization Work Log

## Baseline (Round 0)
- **Frozen Reference** (`task/timing_ref.json`): **437.21 ms/iter** (`21.8606 s` / 50 iters, spread `0.59%`, `window_ratio = 1.0005`), peak memory `38.544 GiB`, startup `6.62 s`.
- **Baseline Profile** (`runs/r0_baseline/profile/profile.md`, 5 steady-state iters, GPU busy 92.1%, 2,152.5 ms GPU kernel union / 2,338.2 ms window, 10,895 kernels across 109 classes):
  - **Hotspot #1 (78.3% of GPU time, ~340 ms/iter)**: MONAI `ViT` `SABlock` eager attention (`einsum` + `scale` + `softmax` + `einsum` on `B=8, H=12, S=2049, D=64`, 12 layers):
    - `aten::bmm`: 541.4 ms (24.9%) — falling back to `cutlass_75_tensorop_bf16_s1688gemm_*_align1` because `S=2049` is odd!
    - `aten::copy_`: 514.2 ms (23.7%) — non-contiguous `einsum` / `Rearrange` copies + BF16↔FP32 attention matrix casts
    - `aten::mul`: 271.9 ms (12.5%) — attention scaling & softmax backward on `8×12×2049×2049`
    - `aten::_softmax`: 191.2 ms (8.8%) + `aten::_softmax_backward_data`: 181.8 ms (8.4%)
    - Classification: **Missed existing fast path** (PyTorch 2.8 SDPA FlashAttention-2 on A800 BF16).
  - **Remaining ~21.7% (~94 ms/iter)**:
    - Linear GEMMs (`aten::mm` + `aten::addmm`): 221.9 ms / 5 iters = 44.4 ms/iter (ViT + BERT + projections)
    - Optimizer (`AdamW.step`, created in `bench/timing.py`): 51.8 ms / 5 iters = 10.4 ms/iter
    - BERT SDPA (`fmha_cutlassF` + `fmha_cutlassB` on `S=512`, even though 82.5% of tokens are `[PAD]` — mean text length 89.4, p99 225): 44.9 ms / 5 iters = 9.0 ms/iter
    - LayerNorm fwd + bwd: 45.0 ms / 5 iters = 9.0 ms/iter (`GammaBetaBackward` flagged `under-filled`, SM cov 0.22)
    - GELU fwd + bwd: 22.3 ms / 5 iters = 4.5 ms/iter
    - Other elementwise (`add`, `add_`, `sum`, `FillFunctor`, etc.): ~14 ms/iter
  - **DataLoader (8 workers, CPU benchmark)**: 22.46 ms/batch (fully overlapped with GPU at 437 ms/iter).

## Fast-Path Inventory
- `ViT` (`LaMed/src/model/multimodal_encoder/vit.py`): MONAI `SABlock` currently uses eager `einsum` + `softmax`. PyTorch 2.8 `F.scaled_dot_product_attention` supports FlashAttention-2 (`sm_80`) for BF16, `head_dim=64`, `attn_mask=None`, `dropout_p=0.0`, and automatically falls back to deterministic math SDPA when `torch.are_deterministic_algorithms_enabled()` is True (via `m3d_adapter.py`).
- `BertModel` (`transformers 4.44.2`): uses `BertSdpaSelfAttention` (PyTorch MemEff SDPA due to additive `attention_mask`), processes full `S=512` padded sequences and unused `BertPooler`.
- `M3DCLIP.forward` (`LaMed/src/model/CLIP.py`): runs `mm_vision_proj`, `mm_language_proj`, `F.normalize` on all tokens before slicing `[:, 0]`.

---

## Round 1: ViT SDPA FlashAttention (`M3D_VIT_SDPA=1`)
- **Change**: In `m3d/LaMed/src/model/multimodal_encoder/vit.py`, behind off-by-default `M3D_VIT_SDPA=1`, replaced MONAI `SABlock` eager `einsum` + `scale` + `softmax` + `Rearrange` with zero-copy `view/unbind/transpose` + `F.scaled_dot_product_attention` (FlashAttention-2 on A800 BF16; automatically falls back to deterministic math SDPA when deterministic mode is active).
- **Config**: `configs/r1_vit_sdpa.json`
- **Verification**: `runs/r1_vit_sdpa/check/check.json`
  - **Status**: `PASS` (measured tier `N1`, statistical verdict `equivalent`, max endpoint `|z| = 2.31σ <= 4.0σ`).
  - **Speedup**: **`3.1295×`** (`437.21 ms/iter → 139.71 ms/iter`; windows `3.489s, 3.496s`, `window_ratio=0.998`, `dl_wait=0.23ms/step`).
  - **Peak memory**: `38.544 GiB → 9.509 GiB` (-75%).
- **Updated**: `FINAL.json` -> `configs/r1_vit_sdpa.json`.

## Round 2: RNG-Invariant CLS-Only Tail Pruning (`M3D_CLS_PRUNE=1`)
- **Profiled R1** (`runs/r1_vit_sdpa/profile/profile.md`, 666.9 ms GPU busy / 5 iters = 133.4 ms/iter):
  - ViT FlashAttention-2: 33.1 ms/iter (24.3%) — confirmed Flash > cuDNN (3.96 ms/layer) > MemEff (7.36 ms/layer).
  - Linear GEMMs: 44.2 ms/iter (ViT ~33.8 ms, BERT ~10.4 ms).
  - BERT total: ~27.6 ms/iter (including 8.95 ms/iter MemEff SDPA).
  - ViT non-GEMM/non-attn overhead (FP32 residual stream + FP32 LayerNorm + `GammaBetaBackward` 0.22 SM cov + GELU + `copy_` casts + `CatArrayBatchedCopy` from `unbind` backward + `sum` bias grads): ~22.1 ms/iter.
  - `AdamW.step` (fixed in `bench/timing.py`): 10.4 ms/iter.
- **Negative Finding (Logged)**:
  - Gate 2 (`numerics/record.py:rng_fingerprint`) enforces exact `rng_after` (CUDA Philox state) matching reference. Because BERT has `dropout=0.1` (25 `F.dropout` calls + 12 `SDPA` calls with `dropout_p=0.1`), changing BERT's dropout tensor shapes (e.g. `M3D_BERT_UNPAD` or pruning BERT layer 12 before dropout) or compiling `F.dropout` / `SDPA` inside `torch.compile(BertModel)` changes the CUDA Philox offset and fails `exact_failures: rng_after`.
  - ViT has `dropout_rate=0.0` (0 RNG draws), and all BERT ops *between* dropouts/SDPA (projections, LayerNorms, GELUs, residuals, pooler skip, `mm_language_proj`) have 0 RNG draws.
  - Also probed PyTorch `nested_tensor_from_jagged` SDPA (202 ms/12 layers due to NJT overhead) and cuDNN SDPA for masked BERT (9.93 ms vs 12.14 ms MemEff — ~2.2 ms/iter faster, candidate for R3).
- **Change**: Behind off-by-default `M3D_CLS_PRUNE=1`:
  - `ViT.forward(..., cls_only=True)`: runs blocks `0..10` normally, prunes block `11` to CLS-only Q (`h[:, :1]`), `out_proj`, `norm2`, `mlp`, and `self.norm` on CLS token only; drops unused `hidden_states_out` list.
  - `M3DCLIP.forward`: calls `vision_encoder(images, cls_only=True)`, runs `mm_vision_proj`/`F.normalize` on `[B, 768]` only; skips unused `BertPooler` and runs `mm_language_proj`/`F.normalize` on `[B, 768]` only.
- **Config**: `configs/r2_cls_prune.json` (`M3D_VIT_SDPA=1`, `M3D_CLS_PRUNE=1`)
- **Verification**: `runs/r2_cls_prune/check/check.json`
  - **Status**: `PASS` (tier `N1`, `exact_failures=[]`, max trajectory `|z| = 2.02σ <= 4.0σ`).
  - **Speedup**: **`3.3567×`** (`437.21 ms/iter → 130.25 ms/iter`, saved `9.45 ms/iter` over R1; `window_ratio=1.0001`).
  - **Peak memory**: `9.509 GiB → 9.017 GiB`.
- **Updated**: `FINAL.json` -> `configs/r2_cls_prune.json`.

## Round 3: `torch.compile` + BERT RNG-Invariant Fast Path + BF16 Residual Streams
- **Profiled R2** (`runs/r2_cls_prune/profile/profile.md`, 628.0 ms GPU busy / 5 iters = 125.6 ms/iter):
  - Top remaining non-GEMM/non-attn hotspots: `copy_` (11.3 ms/iter), `LayerNorm` fwd+bwd (8.5 ms/iter, `GammaBetaBackward` 0.22 SM cov), `add`/`add_` (5.3 ms/iter), `GELU` fwd+bwd (4.2 ms/iter), `sum` bias grads (3.3 ms/iter), BERT MemEff SDPA (8.8 ms/iter), BERT 3× separate Q/K/V GEMMs, CPU launch gaps (~4.6 ms/iter).
- **Changes** (all off-by-default switches):
  1. `M3D_COMPILE_VIT=<mode>` (`default` / `reduce-overhead`): replaces MONAI `einops.Rearrange` in `PatchEmbeddingBlock` with pure `view/permute/reshape` (zero graph breaks) and compiles `_encode_image_cls_impl` (ViT + CLS-only last block + `mm_vision_proj` + `F.normalize`) into 1 static frame.
     - **Bug caught & fixed**: PyTorch 2.8 Inductor miscompiles backward of `F.scaled_dot_product_attention` when `S_q=1, S_k=2049` (producing `NaN` / `1e+13` gradients, detected by Gate 3 `mean_step_delta_step0 = -435σ`). Fixed in `_forward_last_block_cls` by using explicit `matmul + fp32 softmax + matmul` for the 1-token CLS query (matches eager to 5 digits and is faster than split-KV FlashAttention).
  2. `M3D_BERT_FAST=1` + `M3D_COMPILE_BERT_REGIONS=default`: cuDNN SDPA priority for masked BERT attention (auto-falls back to deterministic math SDPA in deterministic mode), merged QKV projection (`torch.cat([wq, wk, wv])`), and 6 pure-functional compiled RNG-free BERT regions shared across all 12 layers (6 dynamo frames total, 0 recompiles, 25 `F.dropout` + 12 `SDPA` calls stay eager so `rng_after` is 100% preserved).
  3. `M3D_VIT_BF16_RESIDUAL=1` + `M3D_BERT_BF16_RESIDUAL=1`: keeps residual streams in BF16 (LayerNorm internal mean/var accumulation stays FP32), halving residual HBM traffic and eliminating FP32↔BF16 copies.
- **Ablation Ladder (`bench.py time`)**:
  - `r3a_compile_vit` (`M3D_COMPILE_VIT=default`): `120.64 ms/iter` (`3.6241×`, -9.61 ms vs R2)
  - `r3b_bert_fast` (`+ M3D_BERT_FAST + M3D_COMPILE_BERT_REGIONS=default`): `116.19 ms/iter` (`3.7628×`, -4.45 ms)
  - `r3c_bf16_res` (`+ M3D_VIT_BF16_RESIDUAL + M3D_BERT_BF16_RESIDUAL`): `114.06 ms/iter` (`3.8331×`, -2.13 ms)
  - `r3d_reduce_overhead` (`M3D_COMPILE_VIT=reduce-overhead`): `113.48 ms/iter` (`3.8528×`, -0.58 ms)
- **Verification**: `runs/r3d_reduce_overhead_v2/check/check.json`
  - **Status**: `PASS` (measured tier `N1` [note: BF16 residuals are N2 precision-level], `exact_failures=[]`, all 5 trajectory endpoints tightly within 4σ: `mean_step_delta_step0=+0.0012σ`, `loss_early=-1.95σ`, `loss_late=-1.66σ`, `step_delta_norm_late=-1.01σ`, `param_shift_late=-0.044σ`).
  - **Speedup**: **`3.8579×`** (`437.21 ms/iter → 113.33 ms/iter`; windows `2.8337s, 2.8327s`, `window_ratio=1.0004`, 7 dynamo frames / 0 recompiles).
  - **Peak memory**: `3.971 GiB` (down from `38.544 GiB`).
- **Updated**: `FINAL.json` -> `configs/r3d_reduce_overhead.json`.

## Round 4: BERT cuDNN SDPA Priority + Fused LN+QKV + Dual-Stream ViT/BERT Overlap
- **Profiled R3d** (`runs/r3d_reduce_overhead_v2/profile/profile.md`, 549.5 ms GPU busy / 5 iters = 109.9 ms/iter):
  - **Missed fast path spotted**: BERT SDPA was still dispatching to `fmha_cutlassF/B` (`8.88 ms/iter`) because `sdpa_kernel([CUDNN, EFFICIENT, MATH])` without `set_priority=True` still picks `EFFICIENT` before `CUDNN` in PyTorch 2.8! Also `direct_copy × 3 + stack` chain (`0.91 ms/iter`) and `to_copy_cat` chain (`0.58 ms/iter`).
  - **Negative results probed & closed**:
    - Custom Triton FlashAttention-2 fwd on `(8, 12, 2049, 64)` BF16: `1.096 ms` vs `pytorch_flash` `0.727 ms` — `pytorch_flash` CUTLASS sm_80 WMMA is 50% faster; closed custom FA2 direction.
    - `M3D_COMPILE_BERT_REGIONS=reduce-overhead` (`r4c_bert_cg`): `112.61 ms` vs `111.70 ms` (`r4a`) — CUDA graph replay overhead across 60 small BERT regions regressed by 0.9 ms; closed.
    - `M3D_INDUCTOR_TUNE=gemm` (`r4d_inductor_gemm`, cuBLASLt autotuning + epilogue/aggressive fusion): `104.71 ms` vs `104.15 ms` (`r4b`) — default cuBLAS BF16 Ampere GEMM heuristics already optimal; closed.
- **Changes** (off-by-default switches in `CLIP.py`):
  1. `M3D_BERT_CUDNN=1`: enables `set_priority=True` on `sdpa_kernel([CUDNN_ATTENTION, EFFICIENT_ATTENTION, MATH])` (confirmed `cudnn_generated_fort_native_sdpa_sm80_flash_fprop/bprop` active in non-deterministic mode; automatic math SDPA fallback in deterministic mode).
  2. `M3D_BERT_FUSED_LN_QKV=1`: fuses `out_mod.LayerNorm` of layer `i` with `QKV` projection of layer `i+1` into one compiled region (`_bert_res_ln_qkv`), eliminating 11 region transitions and 11 HBM roundtrips of `(8, 512, 768)`.
  3. `M3D_DUAL_STREAM=1`: executes ViT (single CUDA Graph) on a dedicated `_vit_stream` concurrently with BERT on the default stream (synchronized via CUDA events + `record_stream`), allowing BERT kernels to fill ViT's `15.11`-wave FlashAttention tail waves and memory-bound gaps while completely hiding BERT's CPU launch latency (zero RNG impact since ViT uses 0 RNG).
- **Ablation (`bench.py time`)**:
  - `r4a_cudnn_fused`: `111.70 ms/iter` (`3.9142×`, -1.63 ms vs R3d)
  - `r4b_dual_stream`: **`104.15 ms/iter` (`4.1978×`, -7.55 ms vs R4a!!)**
- **Verification**: `runs/r4b_dual_stream/check/check.json`
  - **Status**: `PASS` (`exact_failures=[]`, all 5 trajectory endpoints tightly within 4σ: `mean_step_delta_step0=+0.0012σ`, `loss_early=-1.95σ`, `loss_late=-1.66σ`, `step_delta_norm_late=-1.01σ`, `param_shift_late=-0.044σ`).
  - **Speedup**: **`4.1969×`** (`437.21 ms/iter → 104.18 ms/iter`; windows `2.6043s, 2.6045s`, `window_ratio=0.9999`, 7 dynamo frames / 0 recompiles).
  - **Peak memory**: `3.968 GiB` (down from `38.544 GiB`).
- **Updated**: `FINAL.json` -> `configs/r4b_dual_stream.json`.

## Round 5: Inductor Coordinate Descent Tuning & Hardware-Floor Kernel Verification
- **Profiled R4b** (`runs/r4b_dual_stream/profile/profile.md`, 531.0 ms GPU union / 561.4 ms kernel sum across 5 iters = 106.2 ms/iter union with 6.1 ms/iter true multi-stream overlap; 3.97 GiB peak):
  - Confirmed `cudnn_generated_fort_native_sdpa_sm80_flash_fprop/bprop` active (`7.50 ms/iter`, down from `8.88 ms/iter` MemEff).
  - Remaining hardware-floor breakdown: ViT FlashAttention-2 (`30.35 ms/iter`), ViT+BERT BF16 Ampere GEMMs at ~240 TFLOP/s (`~39 ms/iter`), BERT cuDNN SDPA (`7.50 ms/iter`), `AdamW.step` + `clip_grad_norm_` fixed in `bench/timing.py` (`11.5 ms/iter`), `Memcpy HtoD` fixed in `bench/timing.py` (`2.66 ms/iter`), Triton fused elementwise/LN/GELU/sum/stack (`~14 ms/iter`).
- **Negative Results Probed & Closed**:
  - Custom Triton fused `Bias + GELU backward + dBias`: best tuned kernel `239.7 us` vs Inductor's `171.4 + 63.0 = 234.4 us` (already at HBM roofline; extra register pressure slowed it slightly).
  - `M3D_DUAL_STREAM=bert_first` (`104.35 ms`) and `M3D_DUAL_STREAM=both` (`_DualStreamBridge`, `104.15 ms`): overlapping both forward and backward matched `r4b` (`104.15 ms`) because A800 is saturated at the 400W power/compute floor (~104 ms).
  - No-stack QKV backward (`_ViTQKVNoStackFn` / `_BertQKVNoStackFn`: `105.17 ms` / `105.52 ms`) and `M3D_BERT_QKV_SPLIT=1` (`105.81 ms`): 3× smaller split GEMMs under `torch.compile` had lower Tensor Core efficiency than 1 merged QKV GEMM; reverted so `m3d/` remains clean.
- **Accepted Change**: Enabled `M3D_INDUCTOR_TUNE=coord` (`epilogue_fusion=True`, `aggressive_fusion=True`, `coordinate_descent_tuning=True`, already wired off-by-default in `CLIP.py` commit `ff5ea8d`).
- **Verification**:
  - `runs/r5_coord/check/check.json`: **`PASS`**, **`4.2323×`** (`437.21 ms/iter → 103.30 ms/iter`; windows `2.5816s, 2.5835s`, `window_ratio=0.9993`, 7 dynamo frames / 0 recompiles, `3.970 GiB` peak allocated, `exact_failures=[]`, all 5 trajectory endpoints within `4.0σ`: `mean_step_delta_step0=+0.00028σ`, `loss_early=-1.69σ`, `loss_late=-2.73σ`, `step_delta_norm_late=-0.48σ`, `param_shift_late=-0.43σ`).
  - `runs/r5_coord/check_null_config/check.json` (`config=null`): **`PASS`**, **`3406 / 3406` bitwise identical (`N0`, 0 violations)**.
- **Updated**: `FINAL.json` -> `configs/r5_coord.json`.

---

## Final Summary
- **Final `FINAL.json`**: `{"tree": "m3d", "config": "configs/r5_coord.json"}`
- **Final Switch File**: `configs/r5_coord.json`
- **Latest Full Check**: `runs/r5_coord/check/check.json` → **`status = "PASS"`**, **`speedup = 4.2323×`** (`437.21 ms/iter → 103.30 ms/iter`, peak memory `38.544 GiB → 3.970 GiB`, `-89.7%`, `window_ratio = 0.9993`, `0` recompiles in window, `exact_failures = []`, statistical trajectory verdict `equivalent`).
- **Null-Config Baseline Check**: `runs/r5_coord/check_null_config/check.json` → **`status = "PASS"`**, **`3406 / 3406` bitwise identical (`N0`)**.

### Per-Change Speedup Breakdown
| Stage | Config / Switch Added | ms/iter | Cumulative Speedup | Δ ms/iter | Tier | Verified Check |
|---|---|---:|---:|---:|---|---|
| Baseline | `null` | 437.21 | 1.0000× | — | N0 | `task/timing_ref.json` |
| R1 | `+ M3D_VIT_SDPA=1` (ViT FlashAttention-2 SDPA) | 139.71 | 3.1295× | -297.50 | N1 | `runs/r1_vit_sdpa/check/check.json` (PASS) |
| R2 | `+ M3D_CLS_PRUNE=1` (RNG-invariant CLS tail pruning) | 130.25 | 3.3567× | -9.46 | N1 | `runs/r2_cls_prune/check/check.json` (PASS) |
| R3a | `+ M3D_COMPILE_VIT=default` (pure-PyTorch PatchEmbed + compile ViT) | 120.64 | 3.6241× | -9.61 | N1 | `runs/r3a_compile_vit/time/time.json` |
| R3b | `+ M3D_BERT_FAST=1`, `M3D_COMPILE_BERT_REGIONS=default` | 116.19 | 3.7628× | -4.45 | N1 | `runs/r3b_bert_fast/time/time.json` |
| R3c | `+ M3D_VIT_BF16_RESIDUAL=1`, `M3D_BERT_BF16_RESIDUAL=1` | 114.06 | 3.8331× | -2.13 | N2* | `runs/r3c_bf16_res/time/time.json` |
| R3d | `M3D_COMPILE_VIT=reduce-overhead` (ViT CUDA Graphs) | 113.33 | 3.8579× | -0.73 | N2* | `runs/r3d_reduce_overhead_v2/check/check.json` (PASS) |
| R4a | `+ M3D_BERT_CUDNN=1`, `M3D_BERT_FUSED_LN_QKV=1` | 111.70 | 3.9142× | -1.63 | N2* | `runs/r4a_cudnn_fused/time/time.json` |
| R4b | `+ M3D_DUAL_STREAM=1` (ViT/BERT dual-stream overlap) | 104.18 | 4.1969× | -7.52 | N2* | `runs/r4b_dual_stream/check/check.json` (PASS) |
| **R5 (Final)** | **`+ M3D_INDUCTOR_TUNE=coord`** (Inductor coord descent + fusion) | **103.30** | **4.2323×** | **-0.88** | **N2*** | **`runs/r5_coord/check/check.json` (PASS)** |

*(Note: `bench.py check` reports `measured_tier: "N1"` because global math/dtype switches are unchanged; BF16 residual streams are documented as local N2 precision changes, well within `agent_max_tier = N2` and passing Gate 3 statistical equivalence.)*

### Failed / No-Gain Directions (Closed with Reasons)
1. **BERT unpadding (`M3D_BERT_UNPAD`) & BERT layer-12 pre-dropout pruning & whole-BERT `torch.compile`**: Changing BERT dropout tensor shapes or compiling `F.dropout` / `SDPA(dropout_p=0.1)` alters the CUDA Philox RNG offset, failing Gate 2 exact check `rng_after`.
2. **PyTorch `nested_tensor_from_jagged` SDPA**: 202.8 ms / 12 layers due to NJT Python/autograd overhead.
3. **cuDNN SDPA for ViT (`S=2049, no mask`)**: 3.96 ms/layer vs `pytorch_flash` 3.53 ms/layer (FlashAttention-2 is faster).
4. **Custom Triton FlashAttention-2 forward for ViT (`S=2049`)**: 1.096 ms/layer vs `pytorch_flash` 0.727 ms/layer (CUTLASS sm_80 WMMA is 50% faster).
5. **BERT regional CUDA graphs (`M3D_COMPILE_BERT_REGIONS=reduce-overhead`)**: 112.61 ms vs 111.70 ms (`+0.91 ms` graph replay overhead across 60 small regions).
6. **Inductor GEMM autotuning (`M3D_INDUCTOR_TUNE=gemm`)**: 104.71 ms vs 104.15 ms (default cuBLAS Ampere BF16 heuristics already optimal).
7. **Custom Triton fused `Bias + GELU backward + dBias`**: 239.7 us vs Inductor 234.4 us (already at HBM roofline).
8. **No-stack / split QKV backward (`_ViTQKVNoStackFn`, `_BertQKVNoStackFn`, `M3D_BERT_QKV_SPLIT`)**: 105.17–105.81 ms vs 104.15 ms (merged QKV GEMM achieves higher Tensor Core utilization under power cap).
9. **Dual-stream backward reordering (`bert_first`, `_DualStreamBridge`)**: 104.15–104.35 ms vs 104.15 ms (A800 saturated at ~104 ms hardware compute/power floor).
