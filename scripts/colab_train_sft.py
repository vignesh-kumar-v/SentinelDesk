#!/usr/bin/env python3
"""Standalone single-file SFT trainer for Google Colab Tesla T4 (16 GB VRAM).

Zero repo clone and zero package install needed on Colab — uses only stdlib,
torch, transformers, and tqdm (pre-installed on Colab runtimes).

Usage via Colab CLI:
    colab upload scripts/colab_train_sft.py
    colab exec "python3 colab_train_sft.py"

Reads:
    /content/drive/MyDrive/SentinelDesk/data/real/policies.jsonl
    /content/drive/MyDrive/SentinelDesk/data/real/tickets.jsonl

Writes (merged standard HuggingFace safetensors checkpoint + metrics):
    /content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/checkpoint/
    /content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/history.json
    /content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

IGNORE_INDEX = -100

# Canonical SentinelDesk prompt — identical to src/sentineldesk/prompts.py so
# training-time token positions match downstream DPO and serving exactly.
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
    """Frozen fp16/bf16 nn.Linear wrapped with trainable fp32 low-rank factors."""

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
    """Extract only trainable LoRA parameters on CPU (~70 MB vs ~3.4 GB full model)."""
    return {
        name: p.detach().cpu().clone()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def load_lora_state_dict(model: nn.Module, state: dict[str, torch.Tensor]) -> int:
    """Load saved LoRA tensors back into a LoRA-wrapped model."""
    params = dict(model.named_parameters())
    loaded = 0
    with torch.no_grad():
        for name, tensor in state.items():
            if name not in params:
                raise KeyError(f"Checkpoint LoRA parameter {name!r} not found in model")
            params[name].copy_(tensor.to(device=params[name].device, dtype=params[name].dtype))
            loaded += 1
    return loaded


def save_atomic_torch(path: Path, payload: dict) -> None:
    """Write a torch checkpoint atomically so a disconnect mid-save never corrupts it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


# ------------------------------------------------------------------ Data & Prompts
def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_user_prompt(
    ex: dict,
    policies_by_id: dict[str, dict],
    *,
    include_distractors: bool,
    shuffle_seed: int,
) -> str:
    pids: list[str] = []
    for pid in ex.get("ground_truth_policy_ids") or []:
        if pid not in pids:
            pids.append(pid)
    if include_distractors:
        for pid in ex.get("distractor_policy_ids") or []:
            if pid not in pids:
                pids.append(pid)
    if len(pids) > 1:
        random.Random(shuffle_seed).shuffle(pids)

    policy_blocks = []
    for pid in pids:
        p = policies_by_id[pid]
        policy_blocks.append(f"[{p['id']}] {p['title']}\n{' '.join(p['body'].split())}")
    policies_text = "\n\n".join(policy_blocks) if policy_blocks else "(no policy excerpts available)"

    sections = [f"POLICY EXCERPTS\n{policies_text}"]
    history = (ex.get("conversation_history") or [])[-10:]
    if history:
        lines = []
        for turn in history:
            content = str(turn.get("content", "")).strip()
            if not content:
                continue
            role = str(turn.get("role", "")).strip().lower()
            label = "Customer" if role in ("customer", "user") else "Agent"
            lines.append(f"{label}: {content}")
        if lines:
            sections.append("CONVERSATION HISTORY\n" + "\n".join(lines))

    sections.append(f"CUSTOMER MESSAGE\n{ex['customer_query'].strip()}")
    sections.append("Write the reply to send to this customer.")
    return "\n\n".join(sections)


def stratified_subsample(examples: list[dict], limit: int, seed: int) -> list[dict]:
    if limit <= 0 or len(examples) <= limit:
        out = list(examples)
        random.Random(seed).shuffle(out)
        return out
    by_src: dict[str, list[dict]] = defaultdict(list)
    for ex in examples:
        by_src[ex["source"]].append(ex)
    rng = random.Random(seed)
    total = len(examples)
    picked: list[dict] = []
    for src in sorted(by_src):
        bucket = list(by_src[src])
        rng.shuffle(bucket)
        quota = max(1, round(limit * len(bucket) / total))
        picked.extend(bucket[:quota])
    rng.shuffle(picked)
    return picked[:limit]


@dataclass
class TokenizedRow:
    input_ids: list[int]
    labels: list[int]


class RealSFTDataset(Dataset):
    def __init__(
        self,
        examples: list[dict],
        policies_by_id: dict[str, dict],
        tokenizer,
        *,
        max_prompt_tokens: int,
        max_response_tokens: int,
        include_distractors: bool,
        seed: int,
    ):
        self.rows: list[TokenizedRow] = []
        eos = tokenizer.eos_token_id
        for idx, ex in enumerate(examples):
            user_text = render_user_prompt(
                ex,
                policies_by_id,
                include_distractors=include_distractors,
                shuffle_seed=seed + idx,
            )
            messages = [
                {"role": "system", "content": RESOLUTION_SYSTEM},
                {"role": "user", "content": user_text},
            ]
            try:
                p_ids = tokenizer.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                )
            except TypeError:
                p_ids = tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True
                )
            if hasattr(p_ids, "keys"):
                p_ids = p_ids["input_ids"]
            p_ids = list(p_ids[-max_prompt_tokens:])

            r_ids = list(tokenizer(ex["gold_response"], add_special_tokens=False)["input_ids"])
            r_ids = r_ids[: max_response_tokens - 1]
            if eos is not None:
                r_ids.append(eos)

            self.rows.append(
                TokenizedRow(
                    input_ids=p_ids + r_ids,
                    labels=[IGNORE_INDEX] * len(p_ids) + r_ids,
                )
            )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> TokenizedRow:
        return self.rows[idx]


def collate_left_pad(batch: list[TokenizedRow], pad_token_id: int) -> dict[str, torch.Tensor]:
    width = max(len(r.input_ids) for r in batch)
    input_ids = torch.full((len(batch), width), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
    attention = torch.zeros((len(batch), width), dtype=torch.long)
    for i, r in enumerate(batch):
        start = width - len(r.input_ids)
        input_ids[i, start:] = torch.tensor(r.input_ids, dtype=torch.long)
        labels[i, start:] = torch.tensor(r.labels, dtype=torch.long)
        attention[i, start:] = 1
    position_ids = (attention.cumsum(dim=-1) - 1).clamp(min=0)
    first = int((labels != IGNORE_INDEX).float().argmax(dim=-1).min().item())
    logits_to_keep = min(width, width - first + 1)
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention,
        "position_ids": position_ids,
        "logits_to_keep": torch.tensor(logits_to_keep),
    }


# ------------------------------------------------------------------ Loss & Train
def sequence_avg_nll(
    logits: torch.Tensor, labels: torch.Tensor, chunk_size: int = 64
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
    tok_lp = torch.cat(pieces, dim=1) * mask
    avg_lp = tok_lp.sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
    return -avg_lp.mean()


def batch_loss(model, batch: dict[str, torch.Tensor], device: str, chunk_size: int) -> torch.Tensor:
    keep = int(batch["logits_to_keep"])
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        position_ids=batch["position_ids"].to(device),
        logits_to_keep=keep,
    ).logits
    return sequence_avg_nll(logits, batch["labels"][:, -keep:].to(device), chunk_size=chunk_size)


@torch.no_grad()
def evaluate(model, loader: DataLoader, device: str, chunk_size: int) -> dict[str, float]:
    model.eval()
    losses = [float(batch_loss(model, b, device, chunk_size).item()) for b in loader]
    mean_loss = sum(losses) / max(len(losses), 1)
    return {"loss": mean_loss, "ppl": math.exp(min(mean_loss, 20.0))}


def lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone Colab T4 SFT for SentinelDesk")
    parser.add_argument("--base-model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen3-1.7B"))
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR", "/content/drive/MyDrive/SentinelDesk/data/real"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get(
            "OUT_DIR", "/content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b"
        ),
    )
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("EPOCHS", "1")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "1")))
    parser.add_argument("--grad-accum", type=int, default=int(os.environ.get("GRAD_ACCUM", "16")))
    parser.add_argument("--lr", type=float, default=float(os.environ.get("LR", "2e-4")))
    parser.add_argument(
        "--max-train-samples", type=int, default=int(os.environ.get("MAX_TRAIN_SAMPLES", "0"))
    )
    parser.add_argument(
        "--max-val-samples", type=int, default=int(os.environ.get("MAX_VAL_SAMPLES", "600"))
    )
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--max-response-tokens", type=int, default=320)
    parser.add_argument("--lora-r", type=int, default=int(os.environ.get("LORA_R", "16")))
    parser.add_argument("--lora-alpha", type=int, default=int(os.environ.get("LORA_ALPHA", "32")))
    parser.add_argument("--eval-every", type=int, default=int(os.environ.get("EVAL_EVERY", "100")))
    parser.add_argument("--save-every", type=int, default=int(os.environ.get("SAVE_EVERY", "50")))
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=os.environ.get("RESUME", "1") != "0",
        help="automatically resume from out_dir/resume_state.pt if present",
    )
    parser.add_argument("--seed", type=int, default=1337)
    # parse_known_args ignores Jupyter/IPython kernel flags (e.g. `-f kernel.json`)
    # when invoked via `colab exec -f scripts/colab_train_sft.py`.
    args, _ = parser.parse_known_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{major}x) | dtype={dtype}")
    else:
        dtype = torch.float32
        print("WARNING: Running on CPU (dtype=float32)")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = load_jsonl(data_dir / "policies.jsonl")
    policies_by_id = {p["id"]: p for p in policies}
    tickets = load_jsonl(data_dir / "tickets.jsonl")
    train_examples = stratified_subsample(
        [t for t in tickets if t["split"] == "train"], args.max_train_samples, args.seed
    )
    val_examples = stratified_subsample(
        [t for t in tickets if t["split"] == "val"], args.max_val_samples, args.seed + 1
    )
    print(f"Loaded {len(policies)} policies | {len(train_examples)} train / {len(val_examples)} val")

    tok = AutoTokenizer.from_pretrained(args.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_ds = RealSFTDataset(
        train_examples,
        policies_by_id,
        tok,
        max_prompt_tokens=args.max_prompt_tokens,
        max_response_tokens=args.max_response_tokens,
        include_distractors=True,
        seed=args.seed,
    )
    val_ds = RealSFTDataset(
        val_examples,
        policies_by_id,
        tok,
        max_prompt_tokens=args.max_prompt_tokens,
        max_response_tokens=args.max_response_tokens,
        include_distractors=True,
        seed=args.seed + 10_000,
    )
    collate = lambda b: collate_left_pad(b, tok.pad_token_id)  # noqa: E731
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate)

    model = AutoModelForCausalLM.from_pretrained(args.base_model, dtype=dtype).to(device)
    model.config.use_cache = False
    n_lora = apply_lora(model, r=args.lora_r, alpha=args.lora_alpha, dropout=0.05)
    if hasattr(model, "activation_checkpointing_enable"):
        model.activation_checkpointing_enable(
            activation_checkpointing_kwargs={"use_reentrant": False}
        )
    else:
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(
        f"LoRA attached to {n_lora} layers: {n_train:,} / {n_total:,} params ({100*n_train/n_total:.2f}%)"
    )

    optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    batches_per_epoch = math.ceil(len(train_ds) / args.batch_size)
    steps_per_epoch = math.ceil(batches_per_epoch / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    warmup = max(1, int(total_steps * 0.05))
    print(f"Total optimiser steps: {total_steps} (warmup {warmup}, save every {args.save_every} steps)")

    history: dict[str, list[dict]] = {"steps": [], "evals": []}
    hist_path = out_dir / "history.json"
    resume_path = out_dir / "resume_state.pt"
    best_lora_path = out_dir / "best_lora.pt"

    start_epoch = 0
    start_sample_idx = 0
    global_step = 0
    best_eval_loss = float("inf")
    prior_elapsed_s = 0.0

    if args.resume and resume_path.exists():
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        n_loaded = load_lora_state_dict(model, state["lora_state"])
        optim.load_state_dict(state["optimizer_state"])
        start_epoch = int(state["epoch"])
        start_sample_idx = int(state["sample_idx"])
        global_step = int(state["global_step"])
        best_eval_loss = float(state.get("best_eval_loss", float("inf")))
        history = state.get("history") or history
        prior_elapsed_s = float(state.get("elapsed_s", 0.0))
        print(
            f"Resumed from {resume_path}: loaded {n_loaded} LoRA tensors | "
            f"epoch={start_epoch} sample={start_sample_idx}/{len(train_ds)} "
            f"step={global_step}/{total_steps} best_eval_loss={best_eval_loss:.4f}"
        )

    t0 = time.perf_counter()

    if global_step == 0 and not history["evals"]:
        ev0 = evaluate(model, val_loader, device, chunk_size=64)
        ev0["step"] = 0
        history["evals"].append(ev0)
        best_eval_loss = ev0["loss"]
        print(f"[step 0] eval loss={ev0['loss']:.4f} ppl={ev0['ppl']:.2f}")

    for epoch in range(start_epoch, args.epochs):
        # Deterministic per-epoch permutation so mid-epoch resume skips already-seen samples exactly.
        epoch_perm = random.Random(args.seed + epoch).sample(range(len(train_ds)), len(train_ds))
        offset = start_sample_idx if epoch == start_epoch else 0
        remaining_indices = epoch_perm[offset:]
        if not remaining_indices:
            continue

        epoch_loader = DataLoader(
            Subset(train_ds, remaining_indices),
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collate,
        )

        model.train()
        optim.zero_grad(set_to_none=True)
        accum_losses: list[float] = []
        samples_seen = offset
        bar = tqdm(
            epoch_loader,
            desc=f"epoch {epoch + 1}/{args.epochs}",
            initial=offset // args.batch_size,
            total=batches_per_epoch,
        )
        for i, batch in enumerate(bar):
            loss = batch_loss(model, batch, device, chunk_size=64)
            (loss / args.grad_accum).backward()
            accum_losses.append(float(loss.item()))
            samples_seen += int(batch["input_ids"].shape[0])

            is_last = i == len(epoch_loader) - 1
            if (i + 1) % args.grad_accum == 0 or is_last:
                cur_lr = lr_at(global_step, total_steps, warmup, args.lr)
                for g in optim.param_groups:
                    g["lr"] = cur_lr
                gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0))
                optim.step()
                optim.zero_grad(set_to_none=True)

                mean_loss = sum(accum_losses) / len(accum_losses)
                accum_losses.clear()
                global_step += 1
                elapsed_total = prior_elapsed_s + (time.perf_counter() - t0)
                row = {
                    "step": global_step,
                    "epoch": epoch + samples_seen / len(train_ds),
                    "loss": mean_loss,
                    "ppl": math.exp(min(mean_loss, 20.0)),
                    "lr": cur_lr,
                    "grad_norm": gnorm,
                    "elapsed_s": round(elapsed_total, 1),
                }
                history["steps"].append(row)
                bar.set_postfix(loss=f"{mean_loss:.4f}", ppl=f"{row['ppl']:.2f}")

                did_eval = False
                if global_step % args.eval_every == 0 or global_step == total_steps:
                    ev = evaluate(model, val_loader, device, chunk_size=64)
                    ev["step"] = global_step
                    history["evals"].append(ev)
                    print(f"[step {global_step}] eval loss={ev['loss']:.4f} ppl={ev['ppl']:.2f}")
                    if ev["loss"] < best_eval_loss:
                        best_eval_loss = ev["loss"]
                        save_atomic_torch(
                            best_lora_path,
                            {
                                "step": global_step,
                                "eval_loss": best_eval_loss,
                                "lora_state": lora_state_dict(model),
                            },
                        )
                        print(f"  -> saved new best LoRA checkpoint (eval_loss={best_eval_loss:.4f})")
                    model.train()
                    did_eval = True

                hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")

                if did_eval or global_step % args.save_every == 0 or is_last:
                    next_epoch = epoch + 1 if is_last else epoch
                    next_sample = 0 if is_last else samples_seen
                    save_atomic_torch(
                        resume_path,
                        {
                            "epoch": next_epoch,
                            "sample_idx": next_sample,
                            "global_step": global_step,
                            "best_eval_loss": best_eval_loss,
                            "elapsed_s": round(elapsed_total, 1),
                            "lora_state": lora_state_dict(model),
                            "optimizer_state": optim.state_dict(),
                            "history": history,
                        },
                    )
                    print(
                        f"  -> saved resume checkpoint at step {global_step} "
                        f"(epoch {next_epoch}, sample {next_sample}/{len(train_ds)})"
                    )

    merge_lora(model)
    ckpt = out_dir / "checkpoint"
    model.save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)

    summary = {
        "checkpoint": str(ckpt),
        "best_lora_checkpoint": str(best_lora_path) if best_lora_path.exists() else None,
        "best_eval_loss": best_eval_loss,
        "args": vars(args),
        "device": device,
        "dtype": str(dtype),
        "optimiser_steps": global_step,
        "wall_clock_s": round(prior_elapsed_s + (time.perf_counter() - t0), 1),
        "first_eval": history["evals"][0] if history["evals"] else {},
        "last_eval": history["evals"][-1] if history["evals"] else {},
        "last_step": history["steps"][-1] if history["steps"] else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Done! Saved merged HF checkpoint to {ckpt}")


if __name__ == "__main__":
    main()
