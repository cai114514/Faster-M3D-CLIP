# `m3d_clip` — ResearchBoost-Agent Optimization Trace

*Exported with `goal/export_case_trace.sh` (`schema: rba-trace@1`). Host paths, private IPs, and API tokens/credentials have been automatically stripped.*

## Run Summary

| Field | Value |
|---|---|
| **Task** | `m3d_clip` |
| **Agent engine(s)** | `agy` |
| **Model(s)** | `gemini-4-neon-high` |
| **Final check verdict** | `PASS` (`final=True`, tier `N1`, speedup **4.2597×**) |
| **Frozen `evaluator_sha256`** | `9a795a1274e93461793489854e6079f065388bf8af0d3466799f6475d249e3f1` |
| **Candidate `source_digest`** | `9afb9b6015d723b9099a2f230a2a2736d0d00684acb5d13157c80905efbe8a31` |
| **Session files exported** | `1` (`217.7 KiB` gzipped from `947.1 KiB`) |
| **LLM requests** | `92` |
| **Tokens (input / cached / output)** | `0` / `0` / `0` |
| **Tool calls** | `197` |
| **Session wall span** | `92.48 min` |

## Included Artifacts

- `work_log`: [`WORK_LOG.md`](WORK_LOG.md)
- `final_check`: [`final_check.json`](final_check.json)
- `judge_manifest`: [`judge.sha256`](judge.sha256)
- `final_pointer`: [`FINAL.json`](FINAL.json)
- `sessions`: [`sessions/01-agy.sanitized.jsonl.gz`](sessions/01-agy.sanitized.jsonl.gz)

## Tool Call Breakdown

| Tool | Calls |
|---|---:|
| `run_command` | 69 |
| `read_file` | 49 |
| `edit_file` | 37 |
| `write_file` | 36 |
| `update_steps` | 6 |

## Round Timeline (`WORK_LOG.md`: 8 entries, 1 failed/reverted)

| # | Section | Outcome | Max Speedup Mentioned |
|---:|---|---|---:|
| 1 | Baseline (Round 0) | `baseline` | 2049.00× |
| 2 | Fast-Path Inventory | `iteration` | — |
| 3 | Round 1: ViT SDPA FlashAttention (`M3D_VIT_SDPA=1`) | `pass` | — |
| 4 | Round 2: RNG-Invariant CLS-Only Tail Pruning (`M3D_CLS_PRUNE=1`) | `pass` | — |
| 5 | Round 3: `torch.compile` + BERT RNG-Invariant Fast Path + BF16 Residual Streams | `pass` | — |
| 6 | Round 4: BERT cuDNN SDPA Priority + Fused LN+QKV + Dual-Stream ViT/BERT Overlap | `pass` | — |
| 7 | Round 5: Inductor Coordinate Descent Tuning & Hardware-Floor Kernel Verification | `failed_or_reverted` | — |
| 8 | Final Summary | `note` | — |

## Sanitization Audit

- **Redactions applied**: `{"path:exact": 383, "path:generic": 69, "term:custom": 59}`
- **Residual secret self-check**: `0 hits` (`PASS`)
