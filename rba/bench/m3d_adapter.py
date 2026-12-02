"""numerics adapter for M3D-CLIP 3D CT-report vision-language contrastive pretraining.

Loads the candidate tree's `LaMed.src.model.CLIP.M3DCLIP`, `LaMed.src.dataset.multi_dataset.ITRDataset`,
and `LaMed.src.train.train_CLIP.DataCollator`, pre-draws deterministic real 3D CT + radiology report
batches under an isolated RNG stream, and runs BF16 autocast forward + backward + AdamW cosine step.
"""

import hashlib
import math
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from numerics.adapter import Adapter, Objects

WRAPPER_PREFIXES = ("module.", "_orig_mod.", "_checkpoint_wrapped_module.")


def _strip_wrappers(name: str) -> str:
    for p in WRAPPER_PREFIXES:
        name = name.replace(p, "")
    return name


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    while hasattr(model, "_orig_mod") or hasattr(model, "module"):
        if hasattr(model, "_orig_mod"):
            model = model._orig_mod
        elif hasattr(model, "module"):
            model = model.module
    return model


def _digest_tensor(t: torch.Tensor) -> bytes:
    arr = t.detach().cpu().contiguous().view(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(arr)).digest()


def _digest_batch(batch: dict) -> str:
    h = hashlib.sha256()
    for k in ("images", "input_ids", "attention_mask", "labels"):
        t = batch[k]
        h.update(k.encode())
        h.update(str(t.dtype).encode() + str(tuple(t.shape)).encode())
        h.update(_digest_tensor(t))
    return h.hexdigest()[:16]


def _save_rng_state():
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state(),
        torch.cuda.get_rng_state_all() if torch.cuda.is_available() and torch.cuda.is_initialized() else None,
    )


def _restore_rng_state(state):
    py_s, np_s, th_s, cu_s = state
    random.setstate(py_s)
    np.random.set_state(np_s)
    torch.set_rng_state(th_s)
    if cu_s is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.set_rng_state_all(cu_s)


def _seed_all(seed: int):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class M3DCLIPAdapter(Adapter):
    name = "m3d_clip_ct_3d_pretrain"

    def __init__(
        self,
        repo,
        data_root="",
        cap_data_path="",
        bert_dir="",
        batch_size=8,
        max_length=512,
        lr=1e-4,
        weight_decay=0.1,
        warmup_ratio=0.03,
        total_steps=17200,
        bf16=True,
        scratch="/tmp",
        variant=None,
        losses_only=False,
    ):
        self.repo = Path(repo).resolve()
        self.data_root = str(Path(data_root).resolve())
        self.cap_data_path = str(Path(cap_data_path).resolve())
        self.bert_dir = str(Path(bert_dir).resolve())
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.warmup_ratio = float(warmup_ratio)
        self.total_steps = int(total_steps)
        self.bf16 = bool(bf16)
        self.scratch = Path(scratch)
        if variant not in (None, "compile_vision", "tf32_on", "lr102"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.losses_only = bool(losses_only)

        self.case = {}
        self.model = None
        self.optimizer = None
        self.scheduler = None
        self._batches = []
        self._batch_digests = []
        self._last_batch_digest = ""
        self._init_params = None
        self._prev_params = None
        self._last_grad_norm = 0.0
        self._grad_hook_handle = None

    def configure(self, case):
        self.case = dict(case or {})

    def _cleanup_prev(self):
        if self._grad_hook_handle is not None:
            try:
                self._grad_hook_handle.remove()
            except Exception:
                pass
            self._grad_hook_handle = None
        self.model = None
        self.optimizer = None
        self.scheduler = None

    def build(self, seed, golden=False):
        self._cleanup_prev()
        if golden:
            raise NotImplementedError("fp64 golden mode is not used for M3D-CLIP")

        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        if torch.are_deterministic_algorithms_enabled():
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            # PyTorch MemEff/Flash SDPA backward is non-deterministic; force deterministic math SDPA only in deterministic mode
            torch.backends.cuda.enable_flash_sdp(False)
            torch.backends.cuda.enable_mem_efficient_sdp(False)
            torch.backends.cuda.enable_math_sdp(True)

        if self.variant == "tf32_on":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True

        repo_str = str(self.repo)
        if repo_str not in sys.path:
            sys.path.insert(0, repo_str)

        from transformers import BertTokenizer, get_cosine_schedule_with_warmup
        from LaMed.src.dataset.multi_dataset import ITRDataset
        from LaMed.src.model.CLIP import M3DCLIP, M3DCLIPConfig
        from LaMed.src.train.train_CLIP import DataCollator

        _seed_all(seed)
        tokenizer = BertTokenizer.from_pretrained(self.bert_dir, local_files_only=True)

        cfg = M3DCLIPConfig(
            language_model_name_or_path=self.bert_dir,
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
        if self.variant == "compile_vision":
            model.vision_encoder = torch.compile(model.vision_encoder)
        self.model = model

        # Match HF Trainer default AdamW + cosine schedule (with non-zero LR at step 0 via warmup_steps=0 for short-step sensitivity,
        # or start after warmup; here use constant-after-step0 / cosine with step offset so step 0 has full lr sensitivity)
        eff_lr = self.lr * (1.02 if self.variant == "lr102" else 1.0)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=eff_lr, weight_decay=self.weight_decay)
        warmup_steps = int(self.total_steps * self.warmup_ratio)
        self.scheduler = get_cosine_schedule_with_warmup(self.optimizer, num_warmup_steps=warmup_steps, num_training_steps=self.total_steps)
        # Advance scheduler past initial zero-lr step to mid-warmup/post-warmup so step 0 performs a real parameter update
        start_sched_step = int(self.case.get("sched_offset", warmup_steps))
        for _ in range(start_sched_step):
            self.scheduler.step()

        # Pre-draw deterministic real 3D CT + radiology report batches under isolated RNG
        saved_rng = _save_rng_state()
        prev_threads = torch.get_num_threads()
        try:
            import monai.utils as monai_utils
            torch.set_num_threads(1)
            batch_seed = (seed * 100003 + 17) % (2**31 - 1)
            _seed_all(batch_seed)
            monai_utils.set_determinism(seed=batch_seed)
            d_args = SimpleNamespace(
                data_root=self.data_root,
                cap_data_path=self.cap_data_path,
                max_length=self.max_length,
            )
            ds = ITRDataset(d_args, tokenizer, mode="train")
            if hasattr(ds, "transform") and hasattr(ds.transform, "set_random_state"):
                ds.transform.set_random_state(seed=batch_seed)
            collator = DataCollator(gather_all=False)
            num_steps = int(self.case.get("steps", 2))
            order = list(range(len(ds)))
            random.shuffle(order)
            self._batches = []
            self._batch_digests = []
            cursor = 0
            for _ in range(num_steps):
                items = []
                for _b in range(self.batch_size):
                    items.append(ds[order[cursor % len(order)]])
                    cursor += 1
                batch = collator(items)
                frozen_b = {k: v.detach().cpu().contiguous().clone() for k, v in batch.items()}
                self._batches.append(frozen_b)
                self._batch_digests.append(_digest_batch(frozen_b))
            monai_utils.set_determinism(seed=None)
        finally:
            torch.set_num_threads(prev_threads)
            _restore_rng_state(saved_rng)

        self.model.train()

        if self.losses_only:
            raw_net = _unwrap_model(self.model)
            self._init_params = [p.detach().float().clone() for p in raw_net.parameters()]
            self._prev_params = [p.detach().float().clone() for p in raw_net.parameters()]

            def _pre_opt_hook(opt, *_):
                sq = torch.zeros((), dtype=torch.float64, device="cuda")
                for g in opt.param_groups:
                    for p in g["params"]:
                        if p.grad is not None:
                            gn = p.grad.detach().double()
                            sq = sq + (gn * gn).sum()
                self._last_grad_norm = float(torch.sqrt(sq).cpu())

            self._grad_hook_handle = self.optimizer.register_step_pre_hook(_pre_opt_hook)

    def objects(self):
        raw_net = _unwrap_model(self.model)
        return Objects(
            models={"network": raw_net},
            optimizers={"adamw": self.optimizer},
            sync={"network": "replicated"},
            capture_outputs=(),
            count_forwards=False,
        )

    def phases(self):
        return ["train"]

    def set_phase(self, phase, step):
        self.model.train()

    def batch(self, step, rank):
        self._last_batch_digest = self._batch_digests[step]
        return self._batches[step]

    def step(self, step, batch):
        self._last_grad_norm = 0.0
        self.model.train()
        images = batch["images"].cuda(non_blocking=True)
        input_ids = batch["input_ids"].cuda(non_blocking=True)
        attention_mask = batch["attention_mask"].cuda(non_blocking=True)
        labels = batch["labels"].cuda(non_blocking=True)

        self.optimizer.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            out = self.model(images, input_ids, attention_mask, labels)
            loss = out["loss"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.optimizer.step()
        self.scheduler.step()

        res = {"loss": loss.detach()}

        if self.losses_only:
            raw_net = _unwrap_model(self.model)
            step_sq = torch.zeros((), dtype=torch.float64, device="cuda")
            shift_sq = torch.zeros((), dtype=torch.float64, device="cuda")
            abs_sum = torch.zeros((), dtype=torch.float64, device="cuda")
            total_numel = 0
            bias_max_step = torch.zeros((), dtype=torch.float64, device="cuda")
            new_prev = []
            for (pname, p), prev_p, init_p in zip(raw_net.named_parameters(), self._prev_params, self._init_params):
                cur = p.detach().float()
                d_step = (cur - prev_p).double()
                d_init = (cur - init_p).double()
                step_sq = step_sq + (d_step * d_step).sum()
                shift_sq = shift_sq + (d_init * d_init).sum()
                if d_step.numel() > 0:
                    ad = d_step.abs()
                    abs_sum = abs_sum + ad.sum()
                    total_numel += d_step.numel()
                    if pname.startswith("vision_encoder.") and pname.endswith(".bias"):
                        bias_max_step = torch.maximum(bias_max_step, ad.max())
                new_prev.append(cur.clone())
            self._prev_params = new_prev
            step_delta_val = float(torch.sqrt(step_sq).cpu())
            shift_val = float(torch.sqrt(shift_sq).cpu())
            max_step_val = float(bias_max_step.cpu())
            mean_step_val = float((abs_sum / max(total_numel, 1)).cpu())
            res["grad_norm"] = torch.tensor(self._last_grad_norm, dtype=torch.float64)
            res["step_delta_norm"] = torch.tensor(step_delta_val, dtype=torch.float64)
            res["param_shift"] = torch.tensor(shift_val, dtype=torch.float64)
            res["eff_lr_ratio"] = torch.tensor(step_delta_val / max(self._last_grad_norm, 1e-12), dtype=torch.float64)
            res["max_step_delta"] = torch.tensor(max_step_val, dtype=torch.float64)
            res["mean_step_delta"] = torch.tensor(mean_step_val, dtype=torch.float64)
        return res

    def invariants(self):
        return {
            "batch_digest": self._last_batch_digest,
            "batch_size": int(self.batch_size),
            "max_length": int(self.max_length),
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "weight_decay": float(self.weight_decay),
            "bf16": bool(self.bf16),
        }

    def canonical(self, kind, name, tensor):
        clean = _strip_wrappers(name)
        # BertModel pooler is unused by M3DCLIP (which takes last_hidden_state[:, 0]); exclude dead pooler grads/params if None
        if ".pooler." in clean:
            return {}
        return {clean: tensor.detach().contiguous()}
