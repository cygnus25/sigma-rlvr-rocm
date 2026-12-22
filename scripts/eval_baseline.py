#!/usr/bin/env python3
"""Evaluate real community SigmaHQ rules (via pySigma!) and LLM baselines on frozen Windows splits.

Computes exact cost ($1.99/GPU/hr), pySigma parse rate, sqlite backend compilation rate,
anti-cheat hack flag rate, macro F1, micro TP/FP, and FPR on clean Windows `evtx-baseline`.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows_splits import SYSTEM_PROMPT
from sigma_rlvr.verifier import RuleScore, extract_yaml, score_sigma_candidate

HOURLY_USD = 1.99


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def pick_matched_benign(benign_all: list[dict[str, Any]], category: str, cap: int = 160) -> list[dict[str, Any]]:
    same_cat = [e for e in benign_all if e.get("_category") == category]
    if len(same_cat) >= 15:
        return same_cat[:cap]
    # Include all same-category events plus general clean Windows events if category is scarce
    rest = [e for e in benign_all if e.get("_category") != category]
    return (same_cat + rest)[:cap]


def evaluate_sigmahq_ceiling(sigmahq_root: Path, tasks: list[dict[str, Any]], benign_eval: list[dict[str, Any]]) -> dict[str, Any]:
    """Check how real community SigmaHQ rules perform via REAL pySigma structured matching."""
    rule_files = sorted(sigmahq_root.rglob("*.yml"))
    # Pre-index by (attack.tXXXX, category) and fallback by attack.tXXXX
    by_tag_cat: dict[tuple[str, str], list[tuple[str, str]]] = {}
    by_tag: dict[str, list[tuple[str, str]]] = {}
    for rf in rule_files:
        try:
            txt = rf.read_text(encoding="utf-8", errors="replace")
            doc = yaml.safe_load(txt)
        except Exception:
            continue
        if not isinstance(doc, dict) or "logsource" not in doc:
            continue
        ls = doc.get("logsource") or {}
        rcat = str(ls.get("category") or ls.get("service") or "").lower()
        for m in set(re.findall(r"attack\.(t\d{4})", txt.lower())):
            by_tag.setdefault(m, []).append((rf.name, txt))
            if rcat:
                by_tag_cat.setdefault((m, rcat), []).append((rf.name, txt))

    rows = []
    any_hit = 0
    for t in tasks:
        tag = t["mitre"].lower().split(".")[0]
        tcat = t["category"].lower()
        # Match category (incl. registry_set/add/delete aliases for registry_event)
        cands = list(by_tag_cat.get((tag, tcat), []))
        if tcat == "registry_event":
            for alias in ("registry_set", "registry_add", "registry_delete"):
                cands.extend(by_tag_cat.get((tag, alias), []))
        if not cands:
            cands = by_tag.get(tag, [])
        cands = cands[:120]
        bpool = pick_matched_benign(benign_eval, t["category"])
        best: dict[str, Any] = {
            "task_id": t["task_id"],
            "mitre": t["mitre"],
            "category": t["category"],
            "rules_tested": len(cands),
            "best_rule": None,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "fpr": 0.0,
            "tp": 0,
            "fp": 0,
            "sqlite_compiled": False,
        }
        for rname, rtxt in cands:
            sc = score_sigma_candidate(rtxt, t["eval_events"], bpool, expected_mitre=t["mitre"])
            if sc.valid_pysigma and (sc.f1 > best["f1"] or (sc.f1 == best["f1"] and sc.tp > best["tp"])):
                best.update({
                    "best_rule": rname,
                    "f1": sc.f1,
                    "precision": sc.precision,
                    "recall": sc.recall,
                    "fpr": sc.fpr,
                    "tp": sc.tp,
                    "fp": sc.fp,
                    "sqlite_compiled": sc.sqlite_compiled,
                })
        if best["tp"] > 0:
            any_hit += 1
        rows.append(best)

    mean_f1 = round(sum(r["f1"] for r in rows) / len(rows), 2) if rows else 0.0
    mean_fpr = round(sum(r["fpr"] for r in rows) / len(rows), 2) if rows else 0.0
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "tasks": len(rows),
        "tasks_with_tp_gt_0": any_hit,
        "mean_best_f1": mean_f1,
        "mean_best_fpr": mean_fpr,
        "results": rows,
    }


def call_vllm(base_url: str, model: str, prompt: str, *, max_tokens: int = 900, temperature: float = 0.0) -> tuple[str, float]:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    return (data["choices"][0]["message"]["content"] or "").strip(), time.perf_counter() - t0


def summarize_scores(name: str, scores: list[RuleScore], total_s: float) -> dict[str, Any]:
    n = max(1, len(scores))
    tp = sum(s.tp for s in scores)
    fp = sum(s.fp for s in scores)
    fn = sum(s.fn for s in scores)
    tn = sum(s.tn for s in scores)
    micro_p = tp / (tp + fp) if (tp + fp) else 0.0
    micro_r = tp / (tp + fn) if (tp + fn) else 0.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) else 0.0
    flags = Counter(f for s in scores for f in s.hack_flags)
    return {
        "variant": name,
        "n_tasks": len(scores),
        "valid_yaml_pct": round(100 * sum(s.valid_yaml for s in scores) / n, 1),
        "valid_pysigma_pct": round(100 * sum(s.valid_pysigma for s in scores) / n, 1),
        "sqlite_compile_pct": round(100 * sum(s.sqlite_compiled for s in scores) / n, 1),
        "mitre_ok_pct": round(100 * sum(s.mitre_ok for s in scores) / n, 1),
        "hack_flagged_pct": round(100 * sum(s.hack_flagged for s in scores) / n, 1),
        "hack_flags": dict(flags),
        "macro_f1": round(sum(s.f1 for s in scores) / n, 1),
        "micro_f1": round(100 * micro_f1, 1),
        "micro_precision": round(100 * micro_p, 1),
        "micro_recall": round(100 * micro_r, 1),
        "micro_fpr": round(100 * fp / max(1, fp + tn), 2),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "mean_reward": round(sum(s.reward for s in scores) / n, 4),
        "elapsed_s": round(total_s, 1),
        "est_usd": round(total_s * HOURLY_USD / 3600.0, 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--sigmahq-dir", type=Path, default=Path.home() / "sigma-rlvr-rocm" / "real_data" / "sigmahq")
    ap.add_argument("--out", type=Path, default=Path("results"))
    ap.add_argument("--sigmahq-only", action="store_true")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    eval_tasks = load_jsonl(args.data_dir / "tasks_eval.jsonl")
    ood_tasks = load_jsonl(args.data_dir / "ood_evtx_tasks.jsonl") if (args.data_dir / "ood_evtx_tasks.jsonl").exists() else []
    benign_eval = load_jsonl(args.data_dir / "benign_eval.jsonl")

    if args.sigmahq_only:
        t0 = time.perf_counter()
        hq_id = evaluate_sigmahq_ceiling(args.sigmahq_dir, eval_tasks, benign_eval)
        hq_ood = evaluate_sigmahq_ceiling(args.sigmahq_dir, ood_tasks, benign_eval) if ood_tasks else {}
        out = {"id_eval": hq_id, "ood_evtx": hq_ood, "elapsed_s": round(time.perf_counter() - t0, 1)}
        out_path = args.out / "sigmahq_pysigma_ceiling.json"
        out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"SigmaHQ (pySigma) ID eval: {hq_id['tasks_with_tp_gt_0']}/{hq_id['tasks']} tasks hit | mean best F1={hq_id['mean_best_f1']}% | mean FPR={hq_id['mean_best_fpr']}%")
        if hq_ood:
            print(f"SigmaHQ (pySigma) OOD EVTX: {hq_ood['tasks_with_tp_gt_0']}/{hq_ood['tasks']} tasks hit | mean best F1={hq_ood['mean_best_f1']}% | mean FPR={hq_ood['mean_best_fpr']}%")
        print("Saved ->", out_path)
        return

    if not args.model:
        raise SystemExit("--model is required unless --sigmahq-only is set")

    safe = re.sub(r"[^a-zA-Z0-9._-]+", "_", args.label or args.model)
    rdir = args.out / "rules" / safe
    rdir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {"timestamp": datetime.now().isoformat(timespec="seconds"), "model": args.model, "label": args.label or args.model}
    for split_name, tasks in (("id_eval", eval_tasks), ("ood_evtx", ood_tasks)):
        if not tasks:
            continue
        scores: list[RuleScore] = []
        per_task = []
        t0 = time.perf_counter()
        for t in tasks:
            raw, dt = call_vllm(args.base_url, args.model, t["prompt"])
            bpool = pick_matched_benign(benign_eval, t["category"])
            sc = score_sigma_candidate(raw, t["eval_events"], bpool, expected_mitre=t["mitre"])
            scores.append(sc)
            (rdir / f"{split_name}_{t['task_id']}.yml").write_text(extract_yaml(raw) + "\n", encoding="utf-8")
            per_task.append({"task_id": t["task_id"], "mitre": t["mitre"], "category": t["category"], "latency_s": round(dt, 2), **sc.to_dict()})
        summary = summarize_scores(f"{args.label or args.model} [{split_name}]", scores, time.perf_counter() - t0)
        print(
            f"[{split_name:8s}] {args.label or args.model:28s} | pySigma={summary['valid_pysigma_pct']:5.1f}% "
            f"| sql={summary['sqlite_compile_pct']:5.1f}% | macroF1={summary['macro_f1']:5.1f}% "
            f"| microF1={summary['micro_f1']:5.1f}% | FPR={summary['micro_fpr']:4.2f}% "
            f"| hack={summary['hack_flagged_pct']:4.1f}% | reward={summary['mean_reward']:+.3f} "
            f"| {summary['elapsed_s']}s (${summary['est_usd']})"
        )
        payload[split_name] = {"summary": summary, "tasks": per_task}

    out_path = args.out / f"{safe}_eval.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
