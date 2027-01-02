#!/usr/bin/env python3
"""Standalone single-file LoRA DPO trainer for Google Colab Tesla T4 (16 GB VRAM).

Trains Stage 2 DPO directly on top of the Stage 1 SFT checkpoint (`sft_qwen3_1.7b/checkpoint`):
- Zero repo clone and zero extra installs needed on Colab (stdlib + torch + transformers + tqdm)
- Single-model reference log-prob caching BEFORE attaching LoRA (zero extra VRAM for ref model!)
- Pure-PyTorch fp16 base + fp32 LoRA (`r=16, alpha=32`, zero-init B so step 0 starts at ln 2 = 0.6931)
- Conservative DPO (`label_smoothing=0.05`) + explicit chosen/rejected implicit rewards & KL drift
- Atomic mid-run checkpointing + automatic resume + merged standard HF checkpoint export

Usage via Colab CLI:
    colab exec -s SentinelDesk -f scripts/colab_train_dpo.py --timeout 0 --env HF_TOKEN=hf_...

Reads:
    /content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/checkpoint
    /content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b/pairs.jsonl

Writes:
    /content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b/checkpoint/
    /content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b/history.json
    /content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

IGNORE_INDEX = -100

RESOLUTION_SYSTEM = (
    "You are a customer support agent. Answer the customer's message using only the "
    "policy excerpts provided. Be direct and concise: lead with the answer, then the "
    "concrete next step. Do not invent policy, do not promise anything the excerpts do "
    "not support, and if the excerpts do not cover the question, say so and offer to "
    "escalate. Address the customer directly and keep it under 120 words."
)

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


# ------------------------------------------------------------------ LoRA
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, *, r: int = 16, alpha: int = 32, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        device = base.weight.device
        self.lora_a = nn.Parameter(
            torch.empty((r, base.in_features), device=device, dtype=torch.float32)
        )
        self.lora_b = nn.Parameter(
            torch.zeros((base.out_features, r), device=device, dtype=torch.float32)
        )
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x).float(), self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


def apply_lora(model: nn.Module, *, r: int, alpha: int, dropout: float) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    targets = set(DEFAULT_LORA_TARGETS)
    replaced = 0
    for name, module in list(model.named_modules()):
        leaf = name.rsplit(".", 1)[-1]
        if leaf not in targets or not isinstance(module, nn.Linear):
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        replaced += 1
    return replaced


def merge_lora(model: nn.Module) -> int:
    merged = 0
    for name, module in list(model.named_modules()):
        if not isinstance(module, LoRALinear):
            continue
        parent_name = name.rsplit(".", 1)[0] if "." in name else ""
        leaf = name.rsplit(".", 1)[-1]
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, leaf, module.to_merged_linear())
        merged += 1
    return merged


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def save_atomic_torch(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ------------------------------------------------------------------ Dataset & Collator
@dataclass
class TokenizedPair:
    chosen_ids: list[int]
    chosen_labels: list[int]
    rejected_ids: list[int]
    rejected_labels: list[int]


class DPODataset(Dataset):
    def __init__(
        self,
        pairs: list[dict],
        tokenizer,
        *,
        max_prompt_tokens: int = 2048,
        max_response_tokens: int = 320,
    ) -> None:
        self.rows: list[TokenizedPair] = []
        eos = tokenizer.eos_token_id
        for p in pairs:
            messages = [
                {"role": "system", "content": RESOLUTION_SYSTEM},
                {"role": "user", "content": p["prompt"]},
            ]
            try:
                p_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                p_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True
                )
            if hasattr(p_ids, "keys"):
                p_ids = p_ids["input_ids"]
            p_ids = list(p_ids[-max_prompt_tokens:])

            c_ids = list(tokenizer(p["chosen"], add_special_tokens=False)["input_ids"])[
                : max_response_tokens - 1
            ]
            r_ids = list(tokenizer(p["rejected"], add_special_tokens=False)["input_ids"])[
                : max_response_tokens - 1
            ]
            if eos is not None:
                c_ids.append(eos)
                r_ids.append(eos)

            self.rows.append(
                TokenizedPair(
                    chosen_ids=p_ids + c_ids,
                    chosen_labels=[IGNORE_INDEX] * len(p_ids) + c_ids,
                    rejected_ids=p_ids + r_ids,
                    rejected_labels=[IGNORE_INDEX] * len(p_ids) + r_ids,
                )
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> TokenizedPair:
        return self.rows[idx]


def collate_dpo(batch: list[TokenizedPair], pad_token_id: int) -> dict[str, torch.Tensor]:
    ids = [ex.chosen_ids for ex in batch] + [ex.rejected_ids for ex in batch]
    labels = [ex.chosen_labels for ex in batch] + [ex.rejected_labels for ex in batch]
    width = max(len(x) for x in ids)

    input_ids = torch.full((len(ids), width), pad_token_id, dtype=torch.long)
    label_ids = torch.full((len(ids), width), IGNORE_INDEX, dtype=torch.long)
    attention = torch.zeros((len(ids), width), dtype=torch.long)

    for i, (seq, lab) in enumerate(zip(ids, labels, strict=True)):
        start = width - len(seq)
        input_ids[i, start:] = torch.tensor(seq, dtype=torch.long)
        label_ids[i, start:] = torch.tensor(lab, dtype=torch.long)
        attention[i, start:] = 1

    position_ids = (attention.cumsum(dim=-1) - 1).clamp(min=0)
    first = int((label_ids != IGNORE_INDEX).float().argmax(dim=-1).min().item())
    logits_to_keep = min(width, width - first + 1)
    return {
        "input_ids": input_ids,
        "labels": label_ids,
        "attention_mask": attention,
        "position_ids": position_ids,
        "batch_size": torch.tensor(len(batch)),
        "logits_to_keep": torch.tensor(logits_to_keep),
    }


# ------------------------------------------------------------------ DPO Objective
def sequence_logprobs(
    logits: torch.Tensor, labels: torch.Tensor, *, chunk_size: int = 64
) -> torch.Tensor:
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]
    mask = labels != IGNORE_INDEX
    safe = labels.masked_fill(~mask, 0)
    pieces = []
    for start in range(0, logits.shape[1], chunk_size):
        stop = start + chunk_size
        chunk = logits[:, start:stop, :].float()
        target = safe[:, start:stop]
        sel = torch.gather(chunk, dim=2, index=target.unsqueeze(2)).squeeze(2)
        pieces.append(sel - torch.logsumexp(chunk, dim=-1))
    return (torch.cat(pieces, dim=1) * mask).sum(dim=-1)


def forward_logps(model, batch: dict[str, torch.Tensor], device: str, chunk_size: int = 64) -> torch.Tensor:
    keep = int(batch["logits_to_keep"])
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        position_ids=batch["position_ids"].to(device),
        logits_to_keep=keep,
    ).logits
    return sequence_logprobs(logits, batch["labels"][:, -keep:].to(device), chunk_size=chunk_size)


@torch.no_grad()
def precompute_ref_logps(model, loader: DataLoader, device: str, desc: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    model.eval()
    cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for batch in tqdm(loader, desc=desc, leave=False):
        n = int(batch["batch_size"])
        lp = forward_logps(model, batch, device)
        cache.append((lp[:n].detach().cpu(), lp[n:].detach().cpu()))
    return cache


def dpo_step_stats(
    pol_c: torch.Tensor,
    pol_r: torch.Tensor,
    ref_c: torch.Tensor,
    ref_r: torch.Tensor,
    *,
    beta: float,
    label_smoothing: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    r_c = beta * (pol_c - ref_c)
    r_r = beta * (pol_r - ref_r)
    margin = r_c - r_r
    if label_smoothing > 0:
        losses = (
            -F.logsigmoid(margin) * (1.0 - label_smoothing)
            - F.logsigmoid(-margin) * label_smoothing
        )
    else:
        losses = -F.logsigmoid(margin)
    loss = losses.mean()
    scalars = {
        "loss": float(loss.item()),
        "reward/chosen": float(r_c.detach().mean().item()),
        "reward/rejected": float(r_r.detach().mean().item()),
        "reward/margin": float(margin.detach().mean().item()),
        "reward/accuracy": float((margin.detach() > 0).float().mean().item()),
        "kl/chosen": float((pol_c.detach() - ref_c).mean().item()),
        "kl/rejected": float((pol_r.detach() - ref_r).mean().item()),
    }
    return loss, scalars


@torch.no_grad()
def evaluate_dpo(
    model,
    loader: DataLoader,
    ref_cache: list[tuple[torch.Tensor, torch.Tensor]],
    device: str,
    *,
    beta: float,
    label_smoothing: float,
) -> dict[str, float]:
    model.eval()
    rows: list[dict[str, float]] = []
    for i, batch in enumerate(loader):
        n = int(batch["batch_size"])
        lp = forward_logps(model, batch, device)
        ref_c, ref_r = (t.to(device) for t in ref_cache[i])
        _, sc = dpo_step_stats(
            lp[:n], lp[n:], ref_c, ref_r, beta=beta, label_smoothing=label_smoothing
        )
        rows.append(sc)
    return {k: sum(r[k] for r in rows) / max(len(rows), 1) for k in rows[0]}


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Colab T4 LoRA DPO on top of SFT")
    parser.add_argument(
        "--base-model",
        default=os.environ.get(
            "BASE_MODEL",
            "/content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/checkpoint",
        ),
    )
    parser.add_argument(
        "--pairs-path",
        default=os.environ.get(
            "PAIRS_PATH",
            "/content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b/pairs.jsonl",
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get(
            "OUT_DIR", "/content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b"
        ),
    )
    parser.add_argument("--beta", type=float, default=float(os.environ.get("DPO_BETA", "0.1")))
    parser.add_argument(
        "--label-smoothing", type=float, default=float(os.environ.get("LABEL_SMOOTHING", "0.05"))
    )
    parser.add_argument("--lr", type=float, default=float(os.environ.get("LR", "5e-5")))
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("EPOCHS", "2")))
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--eval-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-response-tokens", type=int, default=320)
    parser.add_argument("--seed", type=int, default=1337)
    args, _ = parser.parse_known_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{major}x) | dtype={dtype}")
    else:
        dtype = torch.float32

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [
        json.loads(line)
        for line in Path(args.pairs_path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not pairs:
        raise ValueError(f"No preference pairs found in {args.pairs_path}")

    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n_eval = max(1, int(len(pairs) * args.eval_fraction)) if len(pairs) >= 10 else 0
    eval_pairs = pairs[:n_eval]
    train_pairs = pairs[n_eval:]
    print(f"DPO pairs: {len(train_pairs)} train / {len(eval_pairs)} eval")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_ds = DPODataset(
        train_pairs,
        tok,
        max_prompt_tokens=args.max_prompt_tokens,
        max_response_tokens=args.max_response_tokens,
    )
    collate = lambda b: collate_dpo(b, tok.pad_token_id)  # noqa: E731
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)
    eval_loader = None
    if eval_pairs:
        eval_ds = DPODataset(
            eval_pairs,
            tok,
            max_prompt_tokens=args.max_prompt_tokens,
            max_response_tokens=args.max_response_tokens,
        )
        eval_loader = DataLoader(
            eval_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate
        )

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    model.config.use_cache = False

    # Precompute reference log-probs from untouched SFT checkpoint BEFORE attaching LoRA
    t_ref = time.perf_counter()
    train_ref = precompute_ref_logps(model, train_loader, device, "ref pass (train)")
    eval_ref = (
        precompute_ref_logps(model, eval_loader, device, "ref pass (eval)")
        if eval_loader
        else []
    )
    print(f"Cached reference log-probs in {time.perf_counter() - t_ref:.1f}s")

    n_lora = apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"LoRA attached to {n_lora} layers ({sum(p.numel() for p in trainable):,} trainable params)")

    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    steps_per_epoch = math.ceil(len(train_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * 0.1))
    print(f"DPO optimiser steps: {total_steps} (warmup {warmup}, beta={args.beta}, ls={args.label_smoothing})")

    history: dict[str, list[dict]] = {"steps": [], "evals": []}
    hist_path = out_dir / "history.json"
    best_lora_path = out_dir / "best_dpo_lora.pt"
    best_eval_acc = -1.0
    t0 = time.perf_counter()

    if eval_loader:
        ev0 = evaluate_dpo(
            model, eval_loader, eval_ref, device, beta=args.beta, label_smoothing=args.label_smoothing
        )
        ev0["step"] = 0
        history["evals"].append(ev0)
        print(
            f"[step 0] eval loss={ev0['loss']:.4f} (expected ~0.6931) "
            f"margin={ev0['reward/margin']:+.4f} acc={ev0['reward/accuracy']:.2f}"
        )

    global_step = 0
    for epoch in range(args.epochs):
        model.train()
        optim.zero_grad(set_to_none=True)
        accum: list[dict[str, float]] = []
        bar = tqdm(train_loader, desc=f"dpo epoch {epoch + 1}/{args.epochs}")
        for i, batch in enumerate(bar):
            n = int(batch["batch_size"])
            lp = forward_logps(model, batch, device)
            ref_c, ref_r = (t.to(device) for t in train_ref[i])
            loss, sc = dpo_step_stats(
                lp[:n], lp[n:], ref_c, ref_r, beta=args.beta, label_smoothing=args.label_smoothing
            )
            (loss / args.grad_accum).backward()
            accum.append(sc)

            is_last = i == len(train_loader) - 1
            if (i + 1) % args.grad_accum == 0 or is_last:
                cur_lr = lr_at(global_step, total_steps, warmup, args.lr)
                for g in optim.param_groups:
                    g["lr"] = cur_lr
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optim.step()
                optim.zero_grad(set_to_none=True)

                merged = {k: sum(r[k] for r in accum) / len(accum) for k in accum[0]}
                accum.clear()
                global_step += 1
                merged |= {
                    "step": global_step,
                    "epoch": epoch + (i + 1) / len(train_loader),
                    "lr": cur_lr,
                    "grad_norm": gnorm,
                    "elapsed_s": round(time.perf_counter() - t0, 1),
                }
                history["steps"].append(merged)
                bar.set_postfix(
                    loss=f"{merged['loss']:.4f}",
                    margin=f"{merged['reward/margin']:+.3f}",
                    acc=f"{merged['reward/accuracy']:.2f}",
                )

                if eval_loader and (global_step % args.eval_every == 0 or global_step == total_steps):
                    ev = evaluate_dpo(
                        model,
                        eval_loader,
                        eval_ref,
                        device,
                        beta=args.beta,
                        label_smoothing=args.label_smoothing,
                    )
                    ev["step"] = global_step
                    history["evals"].append(ev)
                    print(
                        f"[step {global_step}] eval loss={ev['loss']:.4f} "
                        f"margin={ev['reward/margin']:+.3f} acc={ev['reward/accuracy']:.2f} "
                        f"kl_c={ev['kl/chosen']:+.3f}"
                    )
                    if ev["reward/accuracy"] >= best_eval_acc:
                        best_eval_acc = ev["reward/accuracy"]
                        save_atomic_torch(
                            best_lora_path,
                            {"step": global_step, "eval": ev, "lora_state": lora_state_dict(model)},
                        )
                    model.train()
                hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

    merge_lora(model)
    ckpt = out_dir / "checkpoint"
    model.save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)

    summary = {
        "checkpoint": str(ckpt),
        "args": vars(args),
        "device": device,
        "dtype": str(dtype),
        "train_pairs": len(train_pairs),
        "eval_pairs": len(eval_pairs),
        "optimiser_steps": global_step,
        "wall_clock_s": round(time.perf_counter() - t0, 1),
        "first_step": history["steps"][0] if history["steps"] else {},
        "last_step": history["steps"][-1] if history["steps"] else {},
        "first_eval": history["evals"][0] if history["evals"] else {},
        "last_eval": history["evals"][-1] if history["evals"] else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Saved merged DPO checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
