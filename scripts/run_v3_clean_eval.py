#!/usr/bin/env python3
"""sigma-rlvr-rocm v3: noise-filtered `process_creation` + high-signal OTRF evaluation.

Removes routine OS background processes (`vssvc.exe`, `Explorer.EXE`, `svchost.exe`,
`SearchIndexer.exe`, `RuntimeBroker.exe`, `dllhost.exe`) from OTRF attack event slices
so the evaluation measures real detection engineering rather than OTRF recording noise.
Saves generated `.yml` rules for every model so any SQLite or anti-cheat failure is auditable.
"""
from __future__ import annotations

import argparse
import gc
import json
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows_splits import SYSTEM_PROMPT
from eval_baseline import evaluate_sigmahq_ceiling, load_jsonl, pick_matched_benign, summarize_scores
from run_v2_ablation import collect_sigmahq_sft, run_scaled_sft
from sigma_rlvr.verifier import extract_yaml, score_sigma_candidate

_NOISE_PROCS = re.compile(
    r"\\(?:vssvc|explorer|svchost|searchindexer|runtimebroker|dllhost|taskhostw|sihost|tiworker|trustedinstaller|conhost|sppsvc|wmiprvse|audiodg|smartscreen)\.exe$",
    re.I,
)


def clean_attack_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    kept = []
    for ev in events:
        img = str(ev.get("Image") or "")
        if img and _NOISE_PROCS.search(img) and not re.search(r"(?:powershell|cmd\.exe|wmic|mimikatz|rubeus|rundll32|regsvr32|mshta|certutil|bitsadmin|net\s+|vssadmin)", str(ev.get("CommandLine") or ""), re.I):
            continue
        kept.append(ev)
    return kept


def filter_clean_tasks(tasks: list[dict[str, Any]], *, min_eval: int = 2) -> list[dict[str, Any]]:
    out = []
    for t in tasks:
        # Focus on high-signal categories + drop obvious OS background noise rows
        ev_clean = clean_attack_events(t["eval_events"])
        if len(ev_clean) >= min_eval:
            tc = dict(t)
            tc["eval_events"] = ev_clean
            out.append(tc)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--sigmahq-dir", type=Path, default=Path("real_data/sigmahq"))
    ap.add_argument("--out", type=Path, default=Path("results/v3_clean_eval.json"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    eval_raw = load_jsonl(args.data_dir / "tasks_eval.jsonl")
    ood_raw = load_jsonl(args.data_dir / "ood_evtx_tasks.jsonl")
    benign_eval = load_jsonl(args.data_dir / "benign_eval.jsonl")

    eval_clean = filter_clean_tasks(eval_raw, min_eval=2)
    ood_clean = filter_clean_tasks(ood_raw, min_eval=2)
    print(f"Cleaned OTRF noise: ID {len(eval_raw)}->{len(eval_clean)} tasks | OOD {len(ood_raw)}->{len(ood_clean)} tasks")
    print(f"  Eval events: ID {sum(len(t['eval_events']) for t in eval_raw)}->{sum(len(t['eval_events']) for t in eval_clean)} | OOD {sum(len(t['eval_events']) for t in ood_raw)}->{sum(len(t['eval_events']) for t in ood_clean)}")

    hq_id = evaluate_sigmahq_ceiling(args.sigmahq_dir, eval_clean, benign_eval)
    hq_ood = evaluate_sigmahq_ceiling(args.sigmahq_dir, ood_clean, benign_eval)
    print(f"SigmaHQ (pySigma, cleaned!) ID: {hq_id['tasks_with_tp_gt_0']}/{hq_id['tasks']} hit | mean F1={hq_id['mean_best_f1']}% | FPR={hq_id['mean_best_fpr']}%")
    print(f"SigmaHQ (pySigma, cleaned!) OOD: {hq_ood['tasks_with_tp_gt_0']}/{hq_ood['tasks']} hit | mean F1={hq_ood['mean_best_f1']}% | FPR={hq_ood['mean_best_fpr']}%")

    sft_rows = collect_sigmahq_sft(args.sigmahq_dir, rng, limit=120)
    q7 = run_scaled_sft("Qwen/Qwen2.5-7B-Instruct", "v3_clean_sft120_qwen7b", sft_rows, eval_clean, ood_clean, benign_eval)
    fs = run_scaled_sft("fdtn-ai/Foundation-Sec-8B-Instruct", "v3_clean_sft120_fsec8b", sft_rows, eval_clean, ood_clean, benign_eval)

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sigmahq_clean_id": {"tasks": hq_id["tasks"], "hits": hq_id["tasks_with_tp_gt_0"], "mean_best_f1": hq_id["mean_best_f1"], "mean_fpr": hq_id["mean_best_fpr"]},
        "sigmahq_clean_ood": {"tasks": hq_ood["tasks"], "hits": hq_ood["tasks_with_tp_gt_0"], "mean_best_f1": hq_ood["mean_best_f1"], "mean_fpr": hq_ood["mean_best_fpr"]},
        "sft120_qwen7b": q7,
        "sft120_fsec8b": fs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ->", args.out)


if __name__ == "__main__":
    main()
