#!/usr/bin/env python3
"""Standalone Colab T4 evaluation script: untouched Qwen3-1.7B base vs. SFT checkpoint.

Zero repo clone and zero extra installs needed on Colab.

Usage via Colab CLI:
    colab exec -s SentinelDesk -f scripts/colab_eval_sft.py --timeout 0 --env HF_TOKEN=hf_...

Reads:
    /content/drive/MyDrive/SentinelDesk/data/real/policies.jsonl
    /content/drive/MyDrive/SentinelDesk/data/real/tickets.jsonl
    /content/drive/MyDrive/SentinelDesk/artifacts/sft_qwen3_1.7b/checkpoint

Writes:
    /content/drive/MyDrive/SentinelDesk/artifacts/eval_sft_vs_base/responses.json
    /content/drive/MyDrive/SentinelDesk/artifacts/eval_sft_vs_base/metrics.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# Identical canonical system prompt used in training and serving.
RESOLUTION_SYSTEM = (
    "You are a customer support agent. Answer the customer's message using only the "
    "policy excerpts provided. Be direct and concise: lead with the answer, then the "
    "concrete next step. Do not invent policy, do not promise anything the excerpts do "
    "not support, and if the excerpts do not cover the question, say so and offer to "
    "escalate. Address the customer directly and keep it under 120 words."
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have",
        "i", "in", "is", "it", "of", "on", "or", "that", "the", "to", "was", "were",
        "will", "with", "you", "your", "we", "our", "this", "can", "if", "not", "please",
    }
)


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def stratified_heldout_sample(heldout: list[dict], n: int, seed: int) -> list[dict]:
    """Sample n held-out tickets evenly across sources (50% ABCD / 50% Doc2Dial) and domains."""
    if n <= 0 or len(heldout) <= n:
        out = list(heldout)
        random.Random(seed).shuffle(out)
        return out

    rng = random.Random(seed)
    by_source: dict[str, list[dict]] = defaultdict(list)
    for row in heldout:
        by_source[row["source"]].append(row)

    picked: list[dict] = []
    sources = sorted(by_source.keys())
    per_source = n // len(sources)
    remainder = n - per_source * len(sources)

    for idx, src in enumerate(sources):
        quota = per_source + (1 if idx < remainder else 0)
        by_dom: dict[str, list[dict]] = defaultdict(list)
        for r in by_source[src]:
            by_dom[r["domain"]].append(r)
        doms = sorted(by_dom.keys())
        for d in doms:
            rng.shuffle(by_dom[d])
        # Round-robin across domains so every domain gets balanced representation.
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
    ex: dict,
    policies_by_id: dict[str, dict],
    *,
    shuffle_seed: int,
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


def format_chat_prompt(tok, user_text: str) -> str:
    messages = [
        {"role": "system", "content": RESOLUTION_SYSTEM},
        {"role": "user", "content": user_text},
    ]
    try:
        return tok.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


@torch.no_grad()
def generate_arm(
    model_path: str,
    prompts: list[str],
    *,
    device: str,
    dtype: torch.dtype,
    batch_size: int,
    max_new_tokens: int,
    max_prompt_tokens: int,
    label: str,
) -> tuple[list[str], float]:
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=dtype).to(device)
    model.eval()

    rendered = [format_chat_prompt(tok, p) for p in prompts]
    outputs: list[str] = []

    for start in tqdm(range(0, len(rendered), batch_size), desc=f"generate [{label}]"):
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
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        new_tokens = gen[:, in_len:]
        decoded = tok.batch_decode(new_tokens, skip_special_tokens=True)
        outputs.extend(text.strip() for text in decoded)

    elapsed = round(time.perf_counter() - t0, 1)
    del model
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return outputs, elapsed


# ------------------------------------------------------------------ Automatic Metrics
def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def token_f1(pred: str, gold: str) -> float:
    p_toks = _tokens(pred)
    g_toks = _tokens(gold)
    if not p_toks or not g_toks:
        return 0.0
    common = sum((Counter(p_toks) & Counter(g_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(p_toks)
    rec = common / len(g_toks)
    return 2 * prec * rec / (prec + rec)


def rouge_l_f1(pred: str, gold: str) -> float:
    a = _tokens(pred)
    b = _tokens(gold)
    if not a or not b:
        return 0.0
    # Standard DP LCS length in O(min(m,n)) space
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok_a in a:
        curr = [0] * (len(b) + 1)
        for j, tok_b in enumerate(b, 1):
            curr[j] = prev[j - 1] + 1 if tok_a == tok_b else max(prev[j], curr[j - 1])
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(a)
    rec = lcs / len(b)
    return 2 * prec * rec / (prec + rec)


def policy_grounding_precision(pred: str, gt_policy_text: str) -> float:
    p_terms = {t for t in _tokens(pred) if t not in _STOPWORDS and len(t) > 2}
    g_terms = {t for t in _tokens(gt_policy_text) if t not in _STOPWORDS and len(t) > 2}
    if not p_terms:
        return 0.0
    return len(p_terms & g_terms) / len(p_terms)


def summarize_arm(rows: list[dict], field: str) -> dict:
    preds = [r[field] for r in rows]
    golds = [r["gold_response"] for r in rows]
    gt_texts = [r["gt_policy_text"] for r in rows]

    f1s = [token_f1(p, g) for p, g in zip(preds, golds, strict=True)]
    rl = [rouge_l_f1(p, g) for p, g in zip(preds, golds, strict=True)]
    gp = [policy_grounding_precision(p, gt) for p, gt in zip(preds, gt_texts, strict=True)]
    words = [len(p.split()) for p in preds]
    chars = [len(p) for p in preds]
    n = max(len(rows), 1)
    return {
        "n": len(rows),
        "token_f1_vs_gold": round(sum(f1s) / n, 4),
        "rouge_l_vs_gold": round(sum(rl) / n, 4),
        "policy_term_overlap": round(sum(gp) / n, 4),
        "mean_words": round(sum(words) / n, 1),
        "median_words": sorted(words)[len(words) // 2] if words else 0,
        "mean_chars": round(sum(chars) / n, 1),
        "pct_empty": round(100.0 * sum(1 for p in preds if not p.strip()) / n, 2),
        "pct_under_20_chars": round(100.0 * sum(1 for c in chars if c < 20) / n, 2),
        "pct_over_120_words": round(100.0 * sum(1 for w in words if w > 120) / n, 2),
        "pct_think_tag_leak": round(100.0 * sum(1 for p in preds if "<think>" in p) / n, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Blind Base vs. SFT evaluation on held-out real tickets")
    parser.add_argument("--base-model", default=os.environ.get("BASE_MODEL", "Qwen/Qwen3-1.7B"))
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
            "OUT_DIR", "/content/drive/MyDrive/SentinelDesk/artifacts/eval_sft_vs_base"
        ),
    )
    parser.add_argument("--n", type=int, default=int(os.environ.get("EVAL_N", "200")))
    parser.add_argument("--batch-size", type=int, default=int(os.environ.get("BATCH_SIZE", "8")))
    parser.add_argument("--max-new-tokens", type=int, default=180)
    parser.add_argument("--max-prompt-tokens", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=1337)
    args, _ = parser.parse_known_args()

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
    heldout = [t for t in tickets if t["split"] == "heldout"]
    sample = stratified_heldout_sample(heldout, args.n, args.seed)
    print(
        f"Evaluating on {len(sample)} held-out tickets "
        f"(abcd={sum(1 for t in sample if t['source'] == 'abcd')}, "
        f"doc2dial={sum(1 for t in sample if t['source'] == 'doc2dial')})"
    )

    prompts: list[str] = []
    policy_lists: list[list[str]] = []
    for idx, ex in enumerate(sample):
        p_text, pids = render_user_prompt(ex, policies_by_id, shuffle_seed=args.seed + idx)
        prompts.append(p_text)
        policy_lists.append(pids)

    base_outputs, base_s = generate_arm(
        args.base_model,
        prompts,
        device=device,
        dtype=dtype,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        label="base",
    )
    sft_outputs, sft_s = generate_arm(
        args.sft_checkpoint,
        prompts,
        device=device,
        dtype=dtype,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        max_prompt_tokens=args.max_prompt_tokens,
        label="sft",
    )

    records: list[dict] = []
    for ex, prompt, pids, base_txt, sft_txt in zip(
        sample, prompts, policy_lists, base_outputs, sft_outputs, strict=True
    ):
        gt_policy_text = "\n\n".join(
            policies_by_id[pid]["body"] for pid in ex["ground_truth_policy_ids"]
        )
        records.append(
            {
                "id": ex["id"],
                "source": ex["source"],
                "domain": ex["domain"],
                "customer_query": ex["customer_query"],
                "conversation_history": ex["conversation_history"],
                "ground_truth_policy_ids": ex["ground_truth_policy_ids"],
                "retrieved_policy_ids": pids,
                "gt_policy_text": gt_policy_text,
                "prompt": prompt,
                "gold_response": ex["gold_response"],
                "base_response": base_txt,
                "sft_response": sft_txt,
            }
        )

    metrics = {
        "n_evaluated": len(records),
        "base_model": args.base_model,
        "sft_checkpoint": args.sft_checkpoint,
        "base_gen_seconds": base_s,
        "sft_gen_seconds": sft_s,
        "overall": {
            "base": summarize_arm(records, "base_response"),
            "sft": summarize_arm(records, "sft_response"),
        },
        "by_source": {
            src: {
                "base": summarize_arm([r for r in records if r["source"] == src], "base_response"),
                "sft": summarize_arm([r for r in records if r["source"] == src], "sft_response"),
            }
            for src in ("abcd", "doc2dial")
        },
    }

    (out_dir / "responses.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\n================ BASE vs. SFT METRICS (HELD-OUT) ================")
    for scope, block in [("OVERALL", metrics["overall"]), ("ABCD", metrics["by_source"]["abcd"]), ("DOC2DIAL", metrics["by_source"]["doc2dial"])]:
        b, s = block["base"], block["sft"]
        print(f"\n[{scope}] (n={b['n']})")
        print(f"  Token F1 vs gold    : base={b['token_f1_vs_gold']:.4f} | sft={s['token_f1_vs_gold']:.4f} ({s['token_f1_vs_gold']-b['token_f1_vs_gold']:+.4f})")
        print(f"  ROUGE-L vs gold     : base={b['rouge_l_vs_gold']:.4f} | sft={s['rouge_l_vs_gold']:.4f} ({s['rouge_l_vs_gold']-b['rouge_l_vs_gold']:+.4f})")
        print(f"  Policy term overlap : base={b['policy_term_overlap']:.4f} | sft={s['policy_term_overlap']:.4f} ({s['policy_term_overlap']-b['policy_term_overlap']:+.4f})")
        print(f"  Mean words          : base={b['mean_words']:.1f}   | sft={s['mean_words']:.1f}")
        print(f"  >120 words / <think>: base={b['pct_over_120_words']:.1f}% / {b['pct_think_tag_leak']:.1f}% | sft={s['pct_over_120_words']:.1f}% / {s['pct_think_tag_leak']:.1f}%")

    print("\n================ SIDE-BY-SIDE SAMPLES ================")
    for src in ("abcd", "doc2dial"):
        subset = [r for r in records if r["source"] == src][:3]
        for r in subset:
            print(f"\n--- [{src.upper()} | {r['domain']} | {r['id']}] ---")
            print(f"Customer : {r['customer_query']}")
            print(f"Gold     : {r['gold_response']}")
            print(f"Base     : {r['base_response']}")
            print(f"SFT      : {r['sft_response']}")

    print(f"\nSaved full outputs to {out_dir}/responses.json and {out_dir}/metrics.json")


if __name__ == "__main__":
    main()
