#!/usr/bin/env python3
"""Standalone timing & profiling runner for M3D-CLIP (1x A800, real training recipe)."""

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader


def _math_mode_snapshot() -> dict:
    b = torch.backends
    out = {}
    for k, fn in (
        ("matmul.allow_tf32", lambda: b.cuda.matmul.allow_tf32),
        ("cudnn.allow_tf32", lambda: b.cudnn.allow_tf32),
        ("float32_matmul_precision", torch.get_float32_matmul_precision),
        ("cudnn.deterministic", lambda: b.cudnn.deterministic),
        ("cudnn.benchmark", lambda: b.cudnn.benchmark),
        ("deterministic_algorithms", torch.are_deterministic_algorithms_enabled),
    ):
        try:
            out[k] = fn()
        except Exception:
            pass
    return out


def _dynamo_frames_total() -> int:
    try:
        import torch._dynamo.utils as du
        return int(du.counters.get("frames", {}).get("total", 0))
    except Exception:
        return 0


def _collect_fingerprint(args, cand_env: dict) -> dict:
    gpu_uuid = None
    gpu_name = None
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        gpu_name = props.name
        gpu_uuid = str(getattr(props, "uuid", ""))
    return {
        "dataset_name": "M3D-Cap-ct_quizze_06",
        "batch_size": int(args.batch_size),
        "max_length": int(args.max_length),
        "bf16": bool(args.bf16),
        "warmup": int(args.warmup),
        "window": int(args.window),
        "repeats": int(args.repeats),
        "mode": args.mode,
        "gpu_name": gpu_name,
        "gpu_uuid": gpu_uuid,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "python": platform.python_version(),
        "math_mode": _math_mode_snapshot(),
        "candidate_environment": dict(sorted(cand_env.items())),
    }


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--data-root", required=True)
    p.add_argument("--cap-data-path", required=True)
    p.add_argument("--bert-dir", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=512)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--bf16", action="store_true", default=True)
    p.add_argument("--mode", choices=("time", "profile", "nsys"), default="time")
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--window", type=int, default=25)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--profile-iters", type=int, default=5)
    p.add_argument("--out-json", required=True)
    p.add_argument("--trace-out", default="")
    p.add_argument("--ops-out", default="")
    p.add_argument("--cand-env-json", default="{}")
    args = p.parse_args()

    t_proc_start = time.perf_counter()
    cand_env = json.loads(args.cand_env_json)

    repo_str = str(Path(args.repo).resolve())
    if repo_str not in sys.path:
        sys.path.insert(0, repo_str)

    from transformers import BertTokenizer, get_cosine_schedule_with_warmup
    from LaMed.src.dataset.multi_dataset import ITRDataset
    from LaMed.src.model.CLIP import M3DCLIP, M3DCLIPConfig
    from LaMed.src.train.train_CLIP import DataCollator

    torch.manual_seed(0)
    np.random.seed(0)

    tokenizer = BertTokenizer.from_pretrained(args.bert_dir, local_files_only=True)
    cfg = M3DCLIPConfig(
        language_model_name_or_path=args.bert_dir,
        local_loss=False,
        gather_loss=False,
        in_channels=1,
        img_size=(32, 256, 256),
        patch_size=(4, 16, 16),
        hidden_size=768,
        mlp_dim=3072,
        num_layers=12,
        num_heads=12,
        pos_embed="perceptron",
        dropout_rate=0.0,
        spatial_dims=3,
        max_text_len=128,
        vocab_size=30522,
    )
    model = M3DCLIP(cfg).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=516, num_training_steps=17200)
    for _ in range(516):
        scheduler.step()

    d_args = SimpleNamespace(
        data_root=args.data_root,
        cap_data_path=args.cap_data_path,
        max_length=args.max_length,
    )
    ds = ITRDataset(d_args, tokenizer, mode="train")
    collator = DataCollator(gather_all=False)
    gen = torch.Generator()
    gen.manual_seed(0)
    train_loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True,
        drop_last=True,
        collate_fn=collator,
        generator=gen,
    )

    def infinite_batches():
        while True:
            for b in train_loader:
                yield b

    dl = infinite_batches()

    def run_step(batch):
        model.train()
        images = batch["images"].cuda(non_blocking=True)
        input_ids = batch["input_ids"].cuda(non_blocking=True)
        attention_mask = batch["attention_mask"].cuda(non_blocking=True)
        labels = batch["labels"].cuda(non_blocking=True)
        optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            loss = model(images, input_ids, attention_mask, labels)["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        return loss

    # Warmup
    t_first_step = None
    for i in range(args.warmup):
        batch = next(dl)
        _ = run_step(batch)
        if i == 0:
            torch.cuda.synchronize()
            t_first_step = time.perf_counter() - t_proc_start
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    frames_before_windows = _dynamo_frames_total()
    window_s = []
    dl_wait_s = []
    iter_s = []

    if args.mode == "time":
        for _rep in range(args.repeats):
            torch.cuda.synchronize()
            w_start = time.perf_counter()
            w_dl = 0.0
            for _step in range(args.window):
                t0 = time.perf_counter()
                batch = next(dl)
                t1 = time.perf_counter()
                w_dl += (t1 - t0)
                _ = run_step(batch)
            torch.cuda.synchronize()
            w_end = time.perf_counter()
            window_s.append(round(w_end - w_start, 6))
            dl_wait_s.append(round(w_dl, 6))
    elif args.mode == "profile":
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=True,
            profile_memory=True,
            with_stack=False,
        ) as prof:
            for _step in range(args.profile_iters):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                batch = next(dl)
                _ = run_step(batch)
                torch.cuda.synchronize()
                iter_s.append(round(time.perf_counter() - t0, 6))
                prof.step()
        if args.trace_out:
            prof.export_chrome_trace(args.trace_out)
        if args.ops_out:
            tbl = prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            Path(args.ops_out).write_text(tbl + "\n")
    elif args.mode == "nsys":
        torch.cuda.cudart().cudaProfilerStart()
        for step in range(args.profile_iters):
            torch.cuda.nvtx.range_push(f"iter_{step}")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            batch = next(dl)
            _ = run_step(batch)
            torch.cuda.synchronize()
            iter_s.append(round(time.perf_counter() - t0, 6))
            torch.cuda.nvtx.range_pop()
        torch.cuda.cudart().cudaProfilerStop()

    frames_after_windows = _dynamo_frames_total()
    peak_alloc = int(torch.cuda.max_memory_allocated())
    peak_resv = int(torch.cuda.max_memory_reserved())
    wall_s = time.perf_counter() - t_proc_start

    result = {
        "status": "ok",
        "mode": args.mode,
        "window_s": window_s,
        "dl_wait_s": dl_wait_s,
        "total_s": round(sum(window_s), 6) if window_s else round(sum(iter_s), 6),
        "iterations_timed": int(args.window * args.repeats) if args.mode == "time" else int(args.profile_iters),
        "s_per_iteration": (
            round(sum(window_s) / (args.window * args.repeats), 6)
            if window_s
            else (round(sum(iter_s) / max(len(iter_s), 1), 6) if iter_s else None)
        ),
        "iter_s": iter_s,
        "dynamo_frames_before": frames_before_windows,
        "dynamo_frames_after": frames_after_windows,
        "recompiled_in_window": bool(frames_after_windows > frames_before_windows),
        "peak_memory_allocated_gib": round(peak_alloc / (1024**3), 3),
        "peak_memory_reserved_gib": round(peak_resv / (1024**3), 3),
        "startup_to_first_iteration_s": round(t_first_step or 0.0, 2),
        "process_wall_s": round(wall_s, 2),
        "fingerprint": _collect_fingerprint(args, cand_env),
    }
    Path(args.out_json).write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
