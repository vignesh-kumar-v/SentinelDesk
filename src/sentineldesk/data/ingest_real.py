"""Orchestrate downloading, normalizing, filtering, and reporting on real support datasets."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ..logging_utils import get_logger
from .abcd import download_abcd, load_abcd
from .doc2dial import download_doc2dial, load_doc2dial
from .filters import filter_and_deduplicate, verify_no_leakage, word_count
from .real_schema import RealDatasetReport, RealPolicy, RealSupportExample
from .schema import dump_json, write_jsonl

log = get_logger(__name__)

VALID_SOURCES: frozenset[str] = frozenset({"abcd", "doc2dial"})
DEFAULT_GDRIVE_SUBPATH = Path("SentinelDesk") / "data" / "real"


def resolve_gdrive_data_dir(
    *,
    colab_root: Path = Path("/content/drive/MyDrive"),
    mac_cloud_root: Path | None = None,
) -> Path | None:
    """Return a mounted Google Drive target directory if available, else None."""
    env_dir = os.environ.get("SD_GDRIVE_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()
    if colab_root.exists():
        return colab_root / DEFAULT_GDRIVE_SUBPATH
    cloud_root = mac_cloud_root or (Path.home() / "Library" / "CloudStorage")
    if cloud_root.exists():
        for entry in sorted(cloud_root.glob("GoogleDrive-*")):
            my_drive = entry / "My Drive"
            if my_drive.exists():
                return my_drive / DEFAULT_GDRIVE_SUBPATH
    return None


def _gdrive_find_child(name: str, parent_id: str | None) -> str | None:
    cmd = ["gdrive", "readonly", "ls"]
    if parent_id:
        cmd.append(parent_id)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        return None
    for line in res.stdout.splitlines():
        if name in line:
            # Parse JSON or tabular output from gdrive CLI
            try:
                parsed = json.loads(line)
                if isinstance(parsed, dict) and parsed.get("name") == name:
                    return str(parsed.get("id"))
            except json.JSONDecodeError:
                parts = line.split()
                if parts and parts[-1] == name:
                    return parts[0]
    return None


def sync_to_gdrive_cli(
    files: list[Path],
    *,
    folder_parts: tuple[str, ...] = ("SentinelDesk", "data", "real"),
) -> None:
    """Upload or update dataset files in Google Drive via the `gdrive` CLI."""
    if shutil.which("gdrive") is None:
        raise RuntimeError(
            "No mounted Google Drive folder found and `gdrive` CLI is not on PATH. "
            "Either run on Colab with Google Drive mounted at /content/drive/MyDrive, "
            "install Google Drive for Desktop on macOS, or pass --out-dir explicitly."
        )
    parent_id: str | None = None
    for part in folder_parts:
        existing = _gdrive_find_child(part, parent_id)
        if existing:
            parent_id = existing
            continue
        cmd = ["gdrive", "mutate", "mkdir", part]
        if parent_id:
            cmd.extend(["--parent", parent_id])
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parent_id = _gdrive_find_child(part, parent_id) or res.stdout.strip().split()[-1]

    for path in files:
        if not path.exists():
            continue
        existing = _gdrive_find_child(path.name, parent_id)
        if existing:
            log.info("Updating %s in Google Drive (file_id=%s)", path.name, existing)
            subprocess.run(["gdrive", "mutate", "update", existing, str(path)], check=True)
        else:
            log.info("Uploading %s to Google Drive (%s)", path.name, "/".join(folder_parts))
            cmd = ["gdrive", "mutate", "upload", str(path)]
            if parent_id:
                cmd.extend(["--parent", parent_id])
            subprocess.run(cmd, check=True)


def _quantile(values: list[int], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


def _length_summary(texts: list[str]) -> dict[str, float]:
    words = [word_count(t) for t in texts]
    chars = [len(t) for t in texts]
    return {
        "median_words": _quantile(words, 0.5),
        "p95_words": _quantile(words, 0.95),
        "median_chars": _quantile(chars, 0.5),
        "p95_chars": _quantile(chars, 0.95),
    }


def build_report(
    raw_count: int,
    kept: list[RealSupportExample],
    policies: list[RealPolicy],
    drops: dict[str, int],
    leakage: dict[str, Any],
) -> RealDatasetReport:
    """Build a deterministic quality, distribution, and leakage report."""
    by_source = dict(sorted(Counter(e.source for e in kept).items()))
    by_split = dict(sorted(Counter(e.split for e in kept).items()))
    by_domain = dict(sorted(Counter(f"{e.source}:{e.domain}" for e in kept).items()))

    nested: dict[str, Counter[str]] = defaultdict(Counter)
    nested_domain: dict[str, Counter[str]] = defaultdict(Counter)
    for e in kept:
        nested[e.source][e.split] += 1
        nested_domain[f"{e.source}:{e.domain}"][e.split] += 1
    by_source_and_split = {
        src: dict(sorted(counts.items())) for src, counts in sorted(nested.items())
    }
    by_domain_and_split = {
        dom: dict(sorted(counts.items())) for dom, counts in sorted(nested_domain.items())
    }

    hist_texts = [
        " ".join(turn.get("content", "") for turn in e.conversation_history) for e in kept
    ]
    length_stats = {
        "customer_query": _length_summary([e.customer_query for e in kept]),
        "conversation_history": _length_summary(hist_texts),
        "gold_response": _length_summary([e.gold_response for e in kept]),
        "policy_body": _length_summary([p.body for p in policies]),
    }

    return RealDatasetReport(
        total_raw=raw_count,
        total_kept=len(kept),
        total_policies=len(policies),
        by_source=by_source,
        by_split=by_split,
        by_source_and_split=by_source_and_split,
        by_domain=by_domain,
        by_domain_and_split=by_domain_and_split,
        drop_counts=drops,
        length_stats=length_stats,
        leakage_check=leakage,
    )


def ingest_real_data(
    sources: list[str],
    *,
    raw_dir: Path,
    out_dir: Path,
    report_path: Path,
    seed: int = 1337,
    force_download: bool = False,
    skip_download: bool = False,
) -> RealDatasetReport:
    """Download, normalize, filter, verify, and persist the real support corpus."""
    cleaned_sources = [s.strip().lower() for s in sources if s.strip()]
    unknown = set(cleaned_sources) - VALID_SOURCES
    if not cleaned_sources or unknown:
        raise ValueError(
            f"Unsupported sources {sorted(unknown)}; valid sources are {sorted(VALID_SOURCES)}"
        )

    all_policies: list[RealPolicy] = []
    all_raw_examples: list[RealSupportExample] = []

    if "abcd" in cleaned_sources:
        abcd_dir = (
            raw_dir / "abcd" if skip_download else download_abcd(raw_dir, force=force_download)
        )
        p_abcd, e_abcd = load_abcd(abcd_dir, seed=seed)
        all_policies.extend(p_abcd)
        all_raw_examples.extend(e_abcd)

    if "doc2dial" in cleaned_sources:
        d2d_dir = (
            raw_dir / "doc2dial"
            if skip_download
            else download_doc2dial(raw_dir, force=force_download)
        )
        p_d2d, e_d2d = load_doc2dial(d2d_dir, seed=seed)
        all_policies.extend(p_d2d)
        all_raw_examples.extend(e_d2d)

    policies_by_id = {p.id: p for p in all_policies}
    kept, drops = filter_and_deduplicate(all_raw_examples, policies_by_id)
    leakage = verify_no_leakage(kept)
    if not leakage["ok"]:
        raise RuntimeError(f"Split leakage detected after filtering: {leakage}")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(out_dir / "policies.jsonl", all_policies)
    write_jsonl(out_dir / "tickets.jsonl", kept)

    report = build_report(
        raw_count=len(all_raw_examples),
        kept=kept,
        policies=all_policies,
        drops=drops,
        leakage=leakage,
    )
    dump_json(report_path, report.model_dump())
    log.info(
        "Ingested real dataset: %d/%d kept across %d policies -> %s",
        report.total_kept,
        report.total_raw,
        report.total_policies,
        out_dir,
    )
    return report
