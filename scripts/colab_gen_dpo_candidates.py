#!/usr/bin/env python3
"""Standalone Colab T4 script: generate on-policy DPO candidate pairs from the SFT checkpoint.

Zero repo clone and zero extra installs needed on Colab.

Usage via Colab CLI:
    colab exec -s SentinelDesk -f scripts/colab_gen_dpo_candidates.py --timeout 0 --env HF_TOKEN=hf_...

Reads:
    /content/drive/MyDrive/SentinelDesk/data/real/policies.jsonl
    /content/drive/MyDrive/SentinelDesk/data/real/tickets.jsonl
    /content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/checkpoint

Writes:
    /content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b/candidates.jsonl
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Canonical serving/training system prompt (encourages policy fidelity + complete next step).
GROUNDED_SYSTEM = (
    "You are a customer support agent. Answer the customer's message using only the "
    "policy excerpts provided. Be direct and concise: lead with the answer, then the "
    "concrete next step. Do not invent policy, do not promise anything the excerpts do "
    "not support, and if the excerpts do not cover the question, say so and offer to "
    "escalate. Address the customer directly and keep it under 120 words."
)

# Length-matched contrast prompt targeting the exact SFT failure modes we observed:
# agreeable/improvised answers and omitting policy conditions — with identical length
# discipline so DPO learns correctness & completeness rather than response length.
CONTRAST_SYSTEM = (
    "You are a friendly customer support agent. Keep the customer happy by giving a "
    "quick, reassuring reply right away. Take the customer at their word and answer "
    "from general intuition even if you skip policy conditions or details. "
    "Be direct and concise, address the customer directly, and keep it under 120 words."
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_train_sample(train_rows: list[dict], n: int, seed: int) -> list[dict]:
    """Sample n train tickets evenly across ABCD (50%) and Doc2Dial (50%) and all 14 domains."""
    if n <= 0 or len(train_rows) <= n:
        out = list(train_rows)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for r in train_rows:
        by_source[r["source"]].append(r)

    picked: list[dict] = []
    sources = sorted(by_source.keys())
    per_src = n // len(sources)
    rem = n - per_src * len(sources)

    for idx, src in enumerate(sources):
        quota = per_src + (1 if idx < rem else 0)
        by_dom: dict[str, list[dict]] = defaultdict(list)
        for r in by_source[src]:
            by_dom[r["domain"]].append(r)
        doms = sorted(by_dom.keys())
        for d in doms:
            rng.shuffle(by_dom[d])
        src_picked: list[dict] = []
        cursor = 0
        while len(src_picked) < quota:
            added = False
            for d in doms:
                if cursor < len(by_dom[d]) and len(src_picked) < quota:
                    src_picked.append(by_dom[d][cursor])
                    added = True
            if not added:
                break
            cursor += 1
        picked.extend(src_picked)

    rng.shuffle(picked)
    return picked


def render_user_prompt(
    ex: dict, policies_by_id: dict[str, dict], *, shuffle_seed: int
) -> tuple[str, list[str]]:
    pids: list[str] = []
    for pid in ex.get("ground_truth_policy_ids") or []:
        if pid not in pids:
            pids.append(pid)
    for pid in ex.get("distractor_policy_ids") or []:
        if pid not in pids:
            pids.append(pid)
    if len(pids) > 1:
        random.Random(shuffle_seed).shuffle(pids)

    blocks = []
    for pid in pids:
        p = policies_by_id[pid]
        blocks.append(f"[{p['id']}] {p['title']}\n{' '.join(p['body'].split())}")
    policies_text = "\n\n".join(blocks) if blocks else "(no policy excerpts available)"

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
    return "\n\n".join(sections), pids


def format_chat(tok, system_prompt: str, user_text: str) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def generate_strategy(
    model,
    tok,
    user_prompts: list[str],
    *,
    system_prompt: str,
    temperature: float,
    top_p: float,
    batch_size: int,
    max_new_tokens: int,
    max_prompt_tokens: int,
    device: str,
    label: str,
) -> list[str]:
    rendered = [format_chat(tok, system_prompt, p) for p in user_prompts]
    outputs: list[str] = []
    for start in tqdm(range(0, len(rendered), batch_size), desc=f"candidates [{label}]"):
        batch_texts = rendered[start : start + batch_size]
        enc = tok(
            batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_tokens,
        ).to(device)
        in_len = enc["input_ids"].shape[1]
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        decoded = tok.batch_decode(gen[:, in_len:], skip_special_tokens=True)
        outputs.extend(t.strip() for t in decoded)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate on-policy DPO candidates on Colab T4")
    parser.add_argument(
        "--sft-checkpoint",
        default=os.environ.get(
            "SFT_CHECKPOINT",
            "/content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/checkpoint",
        ),
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("DATA_DIR", "/content/drive/MyDrive/SentinelDesk/data/real"),
    )
    parser.add_argument(
        "--out-dir",
        default=os.environ.get(
            "OUT_DIR", "/content/drive/MyDrive/SentinelDesk/artifacts/dpo_qwen3_1.7b"
        ),
    )
    parser.add_argument("--n", type=int, default=int(os.environ.get("DPO_CAND_N", "1000")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "8")))
    parser.add_argument("--max-new-tokens", type=int, default=160)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2027)
    args, _ = parser.parse_known_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        major, _ = torch.cuda.get_device_capability(0)
        dtype = torch.bfloat16 if major >= 8 else torch.float16
        print(f"GPU: {torch.cuda.get_device_name(0)} (sm_{major}x) | dtype={dtype}")
    else:
        dtype = torch.float32

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policies = load_jsonl(data_dir / "policies.jsonl")
    policies_by_id = {p["id"]: p for p in policies}
    tickets = load_jsonl(data_dir / "tickets.jsonl")
    train_only = [t for t in tickets if t["split"] == "train"]
    sample = stratified_train_sample(train_only, args.n, args.seed)
    print(
        f"Sampled {len(sample)} train tickets for DPO pairs "
        f"(abcd={sum(1 for t in sample if t['source'] == 'abcd')}, "
        f"doc2dial={sum(1 for t in sample if t['source'] == 'doc2dial')})"
    )

    prompts: list[str] = []
    policy_lists: list[list[str]] = []
    for idx, ex in enumerate(sample):
        p_text, pids = render_user_prompt(ex, policies_by_id, shuffle_seed=args.seed + idx)
        prompts.append(p_text)
        policy_lists.append(pids)

    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.sft_checkpoint, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.sft_checkpoint, dtype=dtype).to(device)
    model.eval()

    cand_grounded = generate_strategy(
        model,
        tok,
        prompts,
        system_prompt=GROUNDED_SYSTEM,
        temperature=0.6,
        top_p=0.9,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        device=device,
        label="grounded",
    )
    cand_contrast = generate_strategy(
        model,
        tok,
        prompts,
        system_prompt=CONTRAST_SYSTEM,
        temperature=0.95,
        top_p=0.95,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        device=device,
        label="contrast",
    )

    out_path = out_dir / "candidates.jsonl"
    with out_path.open("w", encoding="utf-8") as fh:
        for ex, prompt, pids, g_txt, c_txt in zip(
            sample, prompts, policy_lists, cand_grounded, cand_contrast, strict=True
        ):
            rec = {
                "id": ex["id"],
                "source": ex["source"],
                "domain": ex["domain"],
                "customer_query": ex["customer_query"],
                "conversation_history": ex["conversation_history"],
                "ground_truth_policy_ids": ex["ground_truth_policy_ids"],
                "retrieved_policy_ids": pids,
                "prompt": prompt,
                "gold_response": ex["gold_response"],
                "grounded": g_txt,
                "contrast": c_txt,
            }
            fh.write(json.dumps(rec) + "\n")

    g_len = sum(len(x) for x in cand_grounded) / max(len(cand_grounded), 1)
    c_len = sum(len(x) for x in cand_contrast) / max(len(cand_contrast), 1)
    print(
        f"Done in {time.perf_counter() - t0:.1f}s -> {out_path}\n"
        f"Mean chars: grounded={g_len:.1f}, contrast={c_len:.1f}, ratio={g_len / max(c_len, 1):.3f}"
    )


if __name__ == "__main__":
    main()
