"""Minimal pure-PyTorch LoRA adapters for Qwen3 / Qwen2.5 causal LMs.

Why pure PyTorch instead of PEFT + bitsandbytes:
- Zero external adapter/CUDA-kernel version drift on Google Colab Tesla T4.
- Frozen base weights stay in fp16 (3.4 GB for Qwen3-1.7B), while trainable LoRA A/B
  matrices stay in fp32 (~0.28 GB including AdamW moments), avoiding fp16 GradScaler
  underflow on Turing GPUs.
- `merge_lora()` folds W + (alpha/r) * B @ A back into plain nn.Linear modules so the
  saved checkpoint is a standard HuggingFace safetensors directory usable directly by
  DPO, vLLM, transformers, and MLX with no adapter wrapper.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)


class LoRALinear(nn.Module):
    """Drop-in wrapper around a frozen nn.Linear with trainable fp32 low-rank factors."""

    def __init__(
        self,
        base: nn.Linear,
        *,
        r: int = 16,
        alpha: int = 32,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if r <= 0:
            raise ValueError(f"LoRA rank r must be > 0, got {r}")
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)

        self.r = r
        self.alpha = alpha
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        device = base.weight.device
        self.lora_a = nn.Parameter(torch.empty((r, base.in_features), device=device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros((base.out_features, r), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        x_fp32 = self.drop(x).float()
        delta = F.linear(F.linear(x_fp32, self.lora_a), self.lora_b) * self.scaling
        return out + delta.to(out.dtype)

    @torch.no_grad()
    def to_merged_linear(self) -> nn.Linear:
        """Fold LoRA delta into the base Linear weight and return a plain nn.Linear."""
        delta = (self.lora_b @ self.lora_a) * self.scaling
        self.base.weight.add_(delta.to(self.base.weight.dtype))
        return self.base


def apply_lora(
    model: nn.Module,
    *,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.05,
    target_modules: tuple[str, ...] = DEFAULT_LORA_TARGETS,
) -> int:
    """Freeze all base parameters and wrap matching nn.Linear leaves with LoRALinear."""
    for p in model.parameters():
        p.requires_grad_(False)

    targets = set(target_modules)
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
    """Replace every LoRALinear in `model` with its merged plain nn.Linear."""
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


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return (trainable_params, total_params)."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total
