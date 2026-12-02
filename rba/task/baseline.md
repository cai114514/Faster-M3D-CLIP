# Baseline — M3D-CLIP 3D CT-Report Vision-Language Pretraining (M3D-Cap)

- **Upstream**: `BAAI-DCAI/M3D` @ `63e72005a2304eda74579870239bfc7b04b0edae` (`LaMed/src/model/CLIP.py`)
- **Hardware**: 1 × NVIDIA A800-SXM4-80GB (CUDA 12.8, PyTorch 2.8.0+cu128, cuDNN 91002)
- **Workload**: `M3DCLIP` (198.05M params: 12-layer MONAI 3D ViT `32×256×256`, patch `4×16×16`, 2049 tokens + 12-layer `bert-base-uncased`), M3D-Cap `ct_quizze_06` subset (1,379 train / 158 val real 3D CT-report pairs), `batch_size = 8`, `max_length = 512`, BF16 autocast, `AdamW(lr=1e-4, weight_decay=0.1)` + cosine schedule (`warmup_ratio=0.03`).
- **Frozen Timing** (`task/timing_ref.json`):
  - 3 cold-start runs (10 warmup + 2 × 25 timed steps = 50 timed steps/run): `21.9325 s`, `21.8453 s`, `21.8042 s`
  - Mean: **`437.21 ms/iter`** (`21.8606 s` / 50 iters), spread **`0.59%`**, `window_ratio = 1.0005`
  - Peak GPU memory allocated: **`38.544 GiB`**, startup to first iteration: `6.62 s`
- **Reference Profile Summary** (5 steady-state iterations, GPU busy `94.1%`):
  - 10,735 kernels across 101 kernel classes (`2,142.4 ms` GPU kernel union / `2,276.9 ms` window).
  - See `bench.py profile --tree targets/reference --out <dir>` for the full `kernel_util.md` table.
- **Frozen Numerics & Trajectory**:
  - `task/records/ref/`: 2-step deterministic record (`3406` tensor checks). Double-recording of the unmodified reference is **3406 / 3406 bitwise identical (`N0`, 0 violations)**.
  - `task/traj/frozen.json`: 6 independent reference seeds (`101, 102, 104, 105, 106, 107`, 40 steps each), 5 endpoints bounded at `4.0σ` (calibrated for BF16 `ln(8)` ULP floor: 0/42 `compile_vision` rejections, 0/42 `lr×1.02` control passes).
