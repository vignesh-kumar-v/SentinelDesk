"""Raw-PyTorch Supervised Fine-Tuning (SFT) warm-start on real policy-grounded data.

Designed to run cleanly on a single 16 GB Tesla T4 (Google Colab) with Qwen/Qwen3-1.7B:
- Pure-PyTorch fp16 base + fp32 LoRA (no bitsandbytes/PEFT fragility, no T4 bf16 errors)
- Gradient checkpointing + left-padded `logits_to_keep` + chunked log-prob NLL
- Trains strictly on `gold_response` tokens (prompt masked with IGNORE_INDEX)
- Saves a merged standard HuggingFace safetensors checkpoint ready for Phase 2 DPO or eval
"""

from __future__ import annotations

import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from ..data.kb import load_real_policies, retrieve_for_real_example
from ..data.real_schema import RealPolicy, RealSupportExample
from ..data.schema import read_jsonl
from ..logging_utils import get_logger
from ..prompts import RESOLUTION_SYSTEM, real_resolution_user_prompt
from .lora import DEFAULT_LORA_TARGETS, apply_lora, count_parameters, merge_lora
from .loss import IGNORE_INDEX, sequence_logprobs

log = get_logger(__name__)


def resolve_dtype(device: str, requested: str = "auto") -> torch.dtype:
    """Pick the safest native dtype for the hardware (fp16 on Turing T4, bf16 on Ampere+/MPS)."""
    if requested != "auto":
        return {
            "float32": torch.float32,
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
        }[requested]
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        if major >= 8:
            return torch.bfloat16
        return torch.float16
    if device == "mps":
        return torch.bfloat16
    return torch.float32


@dataclass
class SFTConfig:
    base_model: str = "Qwen/Qwen3-1.7B"
    tickets_path: str = "data/real/tickets.jsonl"
    policies_path: str = "data/real/policies.jsonl"
    output_dir: str = "artifacts/sft_qwen3_1.7b"
    epochs: int = 2
    batch_size: int = 1
    grad_accum: int = 16
    learning_rate: float = 2e-4
    warmup_ratio: float = 0.05
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01
    max_prompt_tokens: int = 2048
    max_response_tokens: int = 320
    logprob_chunk_size: int = 64
    max_train_samples: int = 8000
    max_val_samples: int = 600
    include_distractors: bool = True
    use_lora: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    gradient_checkpointing: bool = True
    enable_thinking: bool = False
    eval_every: int = 100
    seed: int = 1337
    device: str = "auto"
    dtype: str = "auto"

    def resolve_device(self) -> str:
        if self.device != "auto":
            return self.device
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"


@dataclass
class TokenizedSFT:
    input_ids: list[int]
    labels: list[int]


class SFTDataset(Dataset):
    """Real multi-turn support examples tokenized with the model's exact chat template."""

    def __init__(
        self,
        examples: list[RealSupportExample],
        policies_by_id: dict[str, RealPolicy],
        tokenizer,
        *,
        max_prompt_tokens: int = 2048,
        max_response_tokens: int = 320,
        include_distractors: bool = True,
        system_prompt: str | None = RESOLUTION_SYSTEM,
        enable_thinking: bool = False,
        seed: int = 1337,
    ) -> None:
        self.tokenizer = tokenizer
        self.policies_by_id = policies_by_id
        self.max_prompt_tokens = max_prompt_tokens
        self.max_response_tokens = max_response_tokens
        self.include_distractors = include_distractors
        self.system_prompt = system_prompt
        self.enable_thinking = enable_thinking
        self.seed = seed
        self.rows: list[TokenizedSFT] = [
            self._encode(ex, idx) for idx, ex in enumerate(examples)
        ]

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> TokenizedSFT:
        return self.rows[idx]

    def _encode_prompt(self, user_text: str) -> list[int]:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": user_text})
        try:
            ids = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
        except TypeError:
            ids = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
        if hasattr(ids, "keys"):
            ids = ids["input_ids"]
        if len(ids) > self.max_prompt_tokens:
            ids = ids[-self.max_prompt_tokens :]
        return list(ids)

    def _encode_response(self, text: str) -> list[int]:
        ids = list(self.tokenizer(text, add_special_tokens=False)["input_ids"])
        ids = ids[: self.max_response_tokens - 1]
        eos = self.tokenizer.eos_token_id
        if eos is not None:
            ids.append(eos)
        return ids

    def _encode(self, ex: RealSupportExample, idx: int) -> TokenizedSFT:
        policy_ids = retrieve_for_real_example(
            ex,
            include_distractors=self.include_distractors,
            shuffle_seed=self.seed + idx,
        )
        user_text = real_resolution_user_prompt(
            ex.customer_query,
            policy_ids,
            conversation_history=ex.conversation_history,
            policies_by_id=self.policies_by_id,
        )
        prompt_ids = self._encode_prompt(user_text)
        resp_ids = self._encode_response(ex.gold_response)
        return TokenizedSFT(
            input_ids=prompt_ids + resp_ids,
            labels=[IGNORE_INDEX] * len(prompt_ids) + resp_ids,
        )


@dataclass
class SFTCollator:
    """Left-pads sequences and computes RoPE-safe position_ids + `logits_to_keep` window."""

    pad_token_id: int

    def __call__(self, batch: list[TokenizedSFT]) -> dict[str, torch.Tensor]:
        width = max(len(ex.input_ids) for ex in batch)
        input_ids = torch.full((len(batch), width), self.pad_token_id, dtype=torch.long)
        label_ids = torch.full((len(batch), width), IGNORE_INDEX, dtype=torch.long)
        attention = torch.zeros((len(batch), width), dtype=torch.long)

        for i, ex in enumerate(batch):
            start = width - len(ex.input_ids)
            input_ids[i, start:] = torch.tensor(ex.input_ids, dtype=torch.long)
            label_ids[i, start:] = torch.tensor(ex.labels, dtype=torch.long)
            attention[i, start:] = 1

        position_ids = (attention.cumsum(dim=-1) - 1).clamp(min=0)
        scored = label_ids != IGNORE_INDEX
        first = int(scored.float().argmax(dim=-1).min().item())
        logits_to_keep = min(width, width - first + 1)

        return {
            "input_ids": input_ids,
            "labels": label_ids,
            "attention_mask": attention,
            "position_ids": position_ids,
            "logits_to_keep": torch.tensor(logits_to_keep),
        }


def stratified_subsample(
    examples: list[RealSupportExample],
    limit: int,
    seed: int,
) -> list[RealSupportExample]:
    """Deterministically subsample up to `limit` examples preserving source proportions."""
    if limit <= 0 or len(examples) <= limit:
        out = list(examples)
        random.Random(seed).shuffle(out)
        return out

    by_source: dict[str, list[RealSupportExample]] = defaultdict(list)
    for ex in examples:
        by_source[ex.source].append(ex)

    rng = random.Random(seed)
    total = len(examples)
    picked: list[RealSupportExample] = []
    for src in sorted(by_source):
        bucket = list(by_source[src])
        rng.shuffle(bucket)
        quota = max(1, round(limit * len(bucket) / total))
        picked.extend(bucket[:quota])

    rng.shuffle(picked)
    return picked[:limit]


def _lr_at(step: int, total: int, warmup: int, peak: float) -> float:
    if step < warmup:
        return peak * (step + 1) / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return peak * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))


def _sft_batch_loss(model, batch: dict[str, torch.Tensor], device: str, chunk_size: int) -> torch.Tensor:
    keep = int(batch["logits_to_keep"])
    logits = model(
        input_ids=batch["input_ids"].to(device),
        attention_mask=batch["attention_mask"].to(device),
        position_ids=batch["position_ids"].to(device),
        logits_to_keep=keep,
    ).logits
    avg_logp = sequence_logprobs(
        logits, batch["labels"][:, -keep:].to(device), average=True, chunk_size=chunk_size
    )
    return -avg_logp.mean()


@torch.no_grad()
def evaluate_sft(model, loader: DataLoader, device: str, chunk_size: int = 64) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    for batch in loader:
        loss = _sft_batch_loss(model, batch, device, chunk_size)
        losses.append(float(loss.item()))
    mean_loss = sum(losses) / max(len(losses), 1)
    return {
        "loss": mean_loss,
        "ppl": math.exp(min(mean_loss, 20.0)),
    }


@dataclass
class SFTHistory:
    steps: list[dict] = field(default_factory=list)
    evals: list[dict] = field(default_factory=list)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"steps": self.steps, "evals": self.evals}, indent=2), encoding="utf-8"
        )


def train_sft(cfg: SFTConfig) -> dict:
    """Run SFT warm-start on data/real/ and save a merged HuggingFace checkpoint."""
    torch.manual_seed(cfg.seed)
    device = cfg.resolve_device()
    dtype = resolve_dtype(device, cfg.dtype)
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("SFT device=%s dtype=%s base=%s lora=%s", device, dtype, cfg.base_model, cfg.use_lora)

    policies = load_real_policies(Path(cfg.policies_path))
    policies_by_id = {p.id: p for p in policies}
    all_tickets = read_jsonl(Path(cfg.tickets_path), RealSupportExample)
    train_raw = [t for t in all_tickets if t.split == "train"]
    val_raw = [t for t in all_tickets if t.split == "val"]
    if not train_raw:
        raise ValueError(f"no train split examples in {cfg.tickets_path}")

    train_examples = stratified_subsample(train_raw, cfg.max_train_samples, cfg.seed)
    val_examples = stratified_subsample(val_raw, cfg.max_val_samples, cfg.seed + 1)
    log.info("SFT examples: %d train / %d val", len(train_examples), len(val_examples))

    tok = AutoTokenizer.from_pretrained(cfg.base_model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    ds_kwargs = {
        "max_prompt_tokens": cfg.max_prompt_tokens,
        "max_response_tokens": cfg.max_response_tokens,
        "include_distractors": cfg.include_distractors,
        "enable_thinking": cfg.enable_thinking,
    }
    train_ds = SFTDataset(train_examples, policies_by_id, tok, seed=cfg.seed, **ds_kwargs)
    collate = SFTCollator(pad_token_id=tok.pad_token_id)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=collate)
    eval_loader = None
    if val_examples:
        val_ds = SFTDataset(val_examples, policies_by_id, tok, seed=cfg.seed + 10_000, **ds_kwargs)
        eval_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=collate)

    model = AutoModelForCausalLM.from_pretrained(cfg.base_model, dtype=dtype).to(device)
    model.config.use_cache = False
    if cfg.use_lora:
        n_lora = apply_lora(
            model,
            r=cfg.lora_r,
            alpha=cfg.lora_alpha,
            dropout=cfg.lora_dropout,
            target_modules=DEFAULT_LORA_TARGETS,
        )
        trainable, total = count_parameters(model)
        log.info(
            "LoRA attached to %d layers: %d trainable / %d total params (%.2f%%)",
            n_lora,
            trainable,
            total,
            100.0 * trainable / max(total, 1),
        )
    if cfg.gradient_checkpointing:
        if hasattr(model, "activation_checkpointing_enable"):
            model.activation_checkpointing_enable(
                activation_checkpointing_kwargs={"use_reentrant": False}
            )
        else:
            model.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False}
            )
        if cfg.use_lora and hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(
        trainable_params,
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
        betas=(0.9, 0.95),
    )

    steps_per_epoch = math.ceil(len(train_loader) / cfg.grad_accum)
    total_steps = steps_per_epoch * cfg.epochs
    warmup = max(1, int(total_steps * cfg.warmup_ratio))
    log.info("SFT optimiser steps: %d (warmup %d)", total_steps, warmup)

    history = SFTHistory()
    hist_path = out_dir / "history.json"
    global_step = 0
    t0 = time.perf_counter()

    if eval_loader:
        ev0 = evaluate_sft(model, eval_loader, device, cfg.logprob_chunk_size)
        ev0["step"] = 0
        history.evals.append(ev0)
        log.info("step 0 (init) | eval loss %.4f ppl %.2f", ev0["loss"], ev0["ppl"])

    for epoch in range(cfg.epochs):
        model.train()
        optim.zero_grad(set_to_none=True)
        accum_losses: list[float] = []
        bar = tqdm(train_loader, desc=f"sft epoch {epoch + 1}/{cfg.epochs}")
        for i, batch in enumerate(bar):
            loss = _sft_batch_loss(model, batch, device, cfg.logprob_chunk_size)
            (loss / cfg.grad_accum).backward()
            accum_losses.append(float(loss.item()))

            is_last = i == len(train_loader) - 1
            if (i + 1) % cfg.grad_accum == 0 or is_last:
                lr = _lr_at(global_step, total_steps, warmup, cfg.learning_rate)
                for g in optim.param_groups:
                    g["lr"] = lr
                gnorm = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.max_grad_norm)
                optim.step()
                optim.zero_grad(set_to_none=True)

                mean_loss = sum(accum_losses) / len(accum_losses)
                accum_losses.clear()
                row = {
                    "step": global_step + 1,
                    "epoch": epoch + (i + 1) / len(train_loader),
                    "loss": mean_loss,
                    "ppl": math.exp(min(mean_loss, 20.0)),
                    "lr": lr,
                    "grad_norm": float(gnorm),
                    "elapsed_s": time.perf_counter() - t0,
                }
                history.steps.append(row)
                bar.set_postfix(loss=f"{mean_loss:.4f}", ppl=f"{row['ppl']:.2f}")
                global_step += 1

                if eval_loader and (global_step % cfg.eval_every == 0 or global_step == total_steps):
                    ev = evaluate_sft(model, eval_loader, device, cfg.logprob_chunk_size)
                    ev["step"] = global_step
                    history.evals.append(ev)
                    log.info("step %d | eval loss %.4f ppl %.2f", global_step, ev["loss"], ev["ppl"])
                    model.train()
                history.save(hist_path)

    if cfg.use_lora:
        n_merged = merge_lora(model)
        log.info("merged %d LoRA layers into base weights for standard HF export", n_merged)

    ckpt = out_dir / "checkpoint"
    model.save_pretrained(ckpt, safe_serialization=True)
    tok.save_pretrained(ckpt)
    (out_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2), encoding="utf-8")
    history.save(hist_path)

    summary = {
        "checkpoint": str(ckpt),
        "base_model": cfg.base_model,
        "device": device,
        "dtype": str(dtype),
        "use_lora": cfg.use_lora,
        "optimiser_steps": global_step,
        "train_examples": len(train_examples),
        "val_examples": len(val_examples),
        "wall_clock_s": round(time.perf_counter() - t0, 1),
        "first_step": history.steps[0] if history.steps else {},
        "last_step": history.steps[-1] if history.steps else {},
        "first_eval": history.evals[0] if history.evals else {},
        "last_eval": history.evals[-1] if history.evals else {},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log.info("saved SFT checkpoint to %s", ckpt)
    return summary
