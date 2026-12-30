import json
from pathlib import Path

import torch
import torch.nn as nn

from sentineldesk.data.real_schema import RealPolicy, RealSupportExample
from sentineldesk.data.schema import write_jsonl
from sentineldesk.dpo.lora import LoRALinear, apply_lora, merge_lora
from sentineldesk.dpo.sft import SFTCollator, SFTConfig, SFTDataset, resolve_dtype


class _TinyToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(16, 16, bias=False)
        self.v_proj = nn.Linear(16, 16, bias=False)
        self.other = nn.Linear(16, 16, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.other(self.q_proj(x) + self.v_proj(x))


def test_lora_zero_init_identity_gradient_flow_and_exact_merge():
    torch.manual_seed(0)
    model = _TinyToyModel()
    x = torch.randn(4, 16)
    y_before = model(x).detach().clone()

    n_replaced = apply_lora(model, r=4, alpha=8, dropout=0.0, target_modules=("q_proj", "v_proj"))
    assert n_replaced == 2
    assert isinstance(model.q_proj, LoRALinear)
    assert isinstance(model.v_proj, LoRALinear)
    assert isinstance(model.other, nn.Linear)

    # Zero-initialized LoRA B means exact identity at init (critical for DPO starting at ln 2)
    y_init = model(x)
    assert torch.allclose(y_before, y_init, atol=1e-6)

    # Only LoRA A/B parameters are trainable
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert len(trainable) == 4
    assert all("lora_" in name for name in trainable)

    # After updating LoRA weights, merging produces the exact same output with plain nn.Linear
    with torch.no_grad():
        model.q_proj.lora_b.fill_(0.25)
    y_adapted = model(x).detach().clone()
    assert not torch.allclose(y_before, y_adapted)

    n_merged = merge_lora(model)
    assert n_merged == 2
    assert type(model.q_proj) is nn.Linear
    assert type(model.v_proj) is nn.Linear
    y_merged = model(x)
    assert torch.allclose(y_adapted, y_merged, atol=1e-5)


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(
        self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False
    ):
        text = " ".join(m["content"] for m in messages)
        # Map words deterministically to ids >= 10
        ids = [10 + (abs(hash(w)) % 50) for w in text.split()]
        return ids + [3]  # generation marker

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (abs(hash(w)) % 50) for w in text.split()]}


def test_sft_dataset_and_collator_mask_prompt_and_compute_position_ids(tmp_path: Path):
    policies_path = tmp_path / "policies.jsonl"
    policies = [
        RealPolicy(
            id="abcd:refund",
            source="abcd",
            domain="product_defect",
            category="product_defect",
            title="Refund",
            body="Refunds are allowed within 30 days.",
        ),
        RealPolicy(
            id="abcd:return",
            source="abcd",
            domain="product_defect",
            category="product_defect",
            title="Return",
            body="Returns must be unworn.",
        ),
    ]
    write_jsonl(policies_path, policies)

    examples = [
        RealSupportExample(
            id="abcd:1:t1",
            source="abcd",
            dialogue_id="abcd:1",
            domain="product_defect",
            category="product_defect",
            conversation_history=[],
            customer_query="Can I get a refund for my order?",
            gold_response="Yes, refunds are available within 30 days.",
            ground_truth_policy_ids=["abcd:refund"],
            distractor_policy_ids=["abcd:return"],
            split="train",
        ),
        RealSupportExample(
            id="abcd:2:t1",
            source="abcd",
            dialogue_id="abcd:2",
            domain="product_defect",
            category="product_defect",
            conversation_history=[{"role": "customer", "content": "Hi there"}],
            customer_query="What is your return policy for jackets?",
            gold_response="Returns must be unworn and sent back within 30 days.",
            ground_truth_policy_ids=["abcd:return"],
            distractor_policy_ids=["abcd:refund"],
            split="train",
        ),
    ]

    tok = _FakeTokenizer()
    ds = SFTDataset(
        examples,
        {p.id: p for p in policies},
        tok,
        max_prompt_tokens=2048,
        max_response_tokens=512,
        seed=1337,
    )
    assert len(ds) == 2

    batch = SFTCollator(pad_token_id=0)([ds[0], ds[1]])
    assert batch["input_ids"].shape[0] == 2
    # Left-padded position_ids must start at 0 for real tokens and stay 0 on pads
    mask = batch["attention_mask"]
    pos = batch["position_ids"]
    for row in range(2):
        real_pos = pos[row][mask[row] == 1].tolist()
        assert real_pos == list(range(len(real_pos)))
    # Response tokens are scored (> 0), prompt tokens are masked (-100)
    assert (batch["labels"] == -100).any()
    assert (batch["labels"] != -100).any()
    assert int(batch["logits_to_keep"]) <= batch["input_ids"].shape[1]


def test_resolve_dtype_defaults_safely():
    assert resolve_dtype("cpu", "auto") == torch.float32
    assert resolve_dtype("cpu", "float16") == torch.float16
    cfg = SFTConfig()
    assert cfg.base_model == "Qwen/Qwen3-1.7B"
    assert cfg.max_prompt_tokens == 2048
    assert cfg.use_lora is True
    assert cfg.gradient_checkpointing is True
    assert json.dumps(cfg.__dict__)


def test_cli_train_sft_and_dpo_help():
    from typer.testing import CliRunner

    from sentineldesk.cli import app

    runner = CliRunner(env={"COLUMNS": "160", "NO_COLOR": "1"})
    r1 = runner.invoke(app, ["train-sft", "--help"])
    assert r1.exit_code == 0, r1.output
    assert "--use-lora" in r1.output
    assert "--max-prompt-tokens" in r1.output

    r2 = runner.invoke(app, ["train-dpo", "--help"])
    assert r2.exit_code == 0, r2.output
    assert "--use-lora" in r2.output
    assert "--gradient-checkpointing" in r2.output
