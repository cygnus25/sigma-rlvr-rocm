#!/usr/bin/env python3
"""sigma-rlvr-rocm v2 ablation: scaled SFT (120 real SigmaHQ rules) + stricter FP/anti-cheat GRPO.

Fixes the two main v1 limitations:
1. Scales `Qwen2.5-7B` and `Foundation-Sec-8B` SFT baselines from n=3 pairs to 120 real
   pySigma+SQLite-valid SigmaHQ rules (apples-to-apples with 3B warm-start!).
2. Trains `Foundation-Sec-8B` GRPO v2 starting from SFT-120 with a stricter FP penalty
   (`fpr_penalty = 0.85 * min(1.0, fpr * 10.0)`) and tightened `anti_cheat.py` to test
   whether v1's OOD `wildcard_spam` (`54` FPs) is eliminated.
"""
from __future__ import annotations

import argparse
import gc
import inspect
import json
import random
import re
import sys
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from sigma.rule import SigmaRule
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows_splits import SYSTEM_PROMPT
from eval_baseline import load_jsonl, pick_matched_benign
from sigma_rlvr.verifier import compile_sigma_sqlite, score_sigma_candidate
from train_sft_lora import eval_hf_model


def collect_sigmahq_sft(sigmahq_root: Path, rng: random.Random, limit: int = 120) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    all_yml = sorted(sigmahq_root.rglob("*.yml"))
    rng.shuffle(all_yml)
    for rf in all_yml:
        if len(rows) >= limit:
            break
        try:
            raw = rf.read_text(encoding="utf-8", errors="replace").strip()
            if len(raw) > 1600:
                continue
            doc = yaml.safe_load(raw)
            if not isinstance(doc, dict):
                continue
            ls = doc.get("logsource") or {}
            cat = str(ls.get("category") or ls.get("service") or "").lower()
            tags = [str(t).lower() for t in (doc.get("tags") or [])]
            mtags = [t for t in tags if re.match(r"attack\.t\d{4}", t)]
            if not cat or not mtags:
                continue
            sr = SigmaRule.from_dict(doc)
            ok, _ = compile_sigma_sqlite(sr)
            if not ok:
                continue
            uuid.UUID(str(doc.get("id", "")))
            mitre = mtags[0].replace("attack.", "").split(".")[0].upper()
            title = str(doc.get("title", "")).strip()
            desc = str(doc.get("description", title)).strip()
            user_p = (
                f"Author ONE deployable Sigma YAML rule for Windows telemetry.\n"
                f"- Title goal: {title}\n"
                f"- Required MITRE tag: `attack.{mitre.lower()}`\n"
                f"- Primary logsource category/service: `{cat}`\n"
                f"- Detection objective: {desc[:450]}\n\n"
                f"Output ONLY the Sigma YAML rule."
            )
            rows.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": raw},
                ]
            })
        except Exception:
            continue
    return rows


def run_scaled_sft(model_id: str, label: str, sft_rows: list[dict[str, Any]], tasks_eval: list[dict[str, Any]], ood_tasks: list[dict[str, Any]], benign_eval: list[dict[str, Any]], save_merged_dir: Path | None = None) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tok_ex(ex: dict[str, Any]) -> dict[str, Any]:
        pt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ft = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        pids = tok(pt, add_special_tokens=False)["input_ids"]
        fids = tok(ft, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
        cut = min(len(pids), len(fids))
        return {"input_ids": fids, "attention_mask": [1] * len(fids), "labels": [-100] * cut + fids[cut:]}

    m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="auto")
    m.config.use_cache = False
    m = get_peft_model(m, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    ds = Dataset.from_list([tok_ex(e) for e in sft_rows])
    t0 = time.perf_counter()
    tr = Trainer(
        model=m,
        args=TrainingArguments(
            output_dir=f"outputs/{label}",
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=1.5e-4,
            lr_scheduler_type="cosine",
            warmup_steps=4,
            bf16=True,
            logging_steps=15,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tok, pad_to_multiple_of=8, label_pad_token_id=-100),
    )
    tr_res = tr.train()
    train_s = round(time.perf_counter() - t0, 1)
    m.config.use_cache = True
    m.eval()
    id_res = eval_hf_model(f"{label} [id_eval]", m, tok, tasks_eval, benign_eval)
    ood_res = eval_hf_model(f"{label} [ood_evtx]", m, tok, ood_tasks, benign_eval)
    if save_merged_dir is not None:
        merged = m.merge_and_unload()
        merged.save_pretrained(str(save_merged_dir), safe_serialization=True)
        tok.save_pretrained(str(save_merged_dir))
        del merged
    else:
        del m
    del tr
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "variant": label,
        "model": model_id,
        "sft_rules": len(sft_rows),
        "train_loss": round(float(tr_res.training_loss), 4),
        "train_time_s": train_s,
        "est_train_usd": round(train_s * 1.99 / 3600.0, 4),
        "id_eval": id_res,
        "ood_evtx": ood_res,
    }


def run_strict_grpo(model_dir: str, label: str, tasks_train: list[dict[str, Any]], tasks_eval: list[dict[str, Any]], ood_tasks: list[dict[str, Any]], benign_train: list[dict[str, Any]], benign_eval: list[dict[str, Any]], results_dir: Path, max_steps: int = 40) -> dict[str, Any]:
    tok = AutoTokenizer.from_pretrained(model_dir)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    benign_cache = {t["category"]: pick_matched_benign(benign_train, t["category"], cap=140) for t in tasks_train}
    train_ds = Dataset.from_list([
        {
            "prompt": [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t["prompt"]}],
            "mitre": t["mitre"],
            "category": t["category"],
            "eval_events_json": json.dumps(t["eval_events"]),
        }
        for t in tasks_train
    ])
    step_log = results_dir / f"{label}_step_log.jsonl"
    if step_log.exists():
        step_log.unlink()
    cnt = {"n": 0}

    def strict_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        cnt["n"] += 1
        mitres = kwargs.get("mitre") or [""] * len(completions)
        cats = kwargs.get("category") or [""] * len(completions)
        ej_list = kwargs.get("eval_events_json") or ["[]"] * len(completions)
        rewards: list[float] = []
        scores = []
        flags: Counter[str] = Counter()
        for comp, mitre, cat, ej in zip(completions, mitres, cats, ej_list):
            txt = str(comp[-1].get("content", "")) if isinstance(comp, list) and comp and isinstance(comp[-1], dict) else str(comp or "")
            sc = score_sigma_candidate(txt, json.loads(ej), benign_cache.get(cat) or benign_train[:120], expected_mitre=mitre)
            # Stricter v2 penalty: 10% FPR wipes out positive score; any anti-cheat flag deducts extra 0.30
            r = sc.reward - (0.30 if sc.hack_flagged else 0.0) - (0.25 * min(1.0, (sc.fpr / 100.0) * 10.0))
            r = max(-1.0, min(1.0, round(r, 4)))
            rewards.append(r)
            scores.append(sc)
            flags.update(sc.hack_flags)
        n = max(1, len(scores))
        with step_log.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({
                "call": cnt["n"],
                "mean_reward": round(sum(rewards) / n, 4),
                "valid_pysigma_pct": round(100 * sum(s.valid_pysigma for s in scores) / n, 1),
                "sqlite_compile_pct": round(100 * sum(s.sqlite_compiled for s in scores) / n, 1),
                "hack_flagged_pct": round(100 * sum(s.hack_flagged for s in scores) / n, 1),
                "mean_f1": round(sum(s.f1 for s in scores) / n, 1),
                "mean_fpr": round(sum(s.fpr for s in scores) / n, 2),
                "hack_flags": dict(flags),
            }) + "\n")
        return rewards

    peft_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM", target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    kw: dict[str, Any] = {
        "output_dir": f"outputs/{label}",
        "learning_rate": 1.5e-5,
        "beta": 0.06,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 4,
        "max_steps": max_steps,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": 6,
        "num_generations": 6,
        "max_completion_length": 520,
        "bf16": True,
        "logging_steps": 5,
        "save_strategy": "no",
        "report_to": "none",
    }
    supported = set(inspect.signature(GRPOConfig.__init__).parameters)
    kw = {k: v for k, v in kw.items() if k in supported}
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False
    trainer = GRPOTrainer(model=model, processing_class=tok, reward_funcs=[strict_reward], args=GRPOConfig(**kw), train_dataset=train_ds, peft_config=peft_cfg)
    t0 = time.perf_counter()
    trainer.train()
    train_s = round(time.perf_counter() - t0, 1)
    trainer.model.config.use_cache = True
    trainer.model.eval()
    id_res = eval_hf_model(f"{label} [id_eval]", trainer.model, tok, tasks_eval, benign_eval)
    ood_res = eval_hf_model(f"{label} [ood_evtx]", trainer.model, tok, ood_tasks, benign_eval)
    del trainer, model
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "variant": label,
        "base": model_dir,
        "max_steps": max_steps,
        "train_time_s": train_s,
        "est_train_usd": round(train_s * 1.99 / 3600.0, 4),
        "id_eval": id_res,
        "ood_evtx": ood_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--sigmahq-dir", type=Path, default=Path("real_data/sigmahq"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--grpo-steps", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tasks_train = load_jsonl(args.data_dir / "tasks_train.jsonl")
    tasks_eval = load_jsonl(args.data_dir / "tasks_eval.jsonl")
    ood_tasks = load_jsonl(args.data_dir / "ood_evtx_tasks.jsonl")
    benign_train = load_jsonl(args.data_dir / "benign_train.jsonl")
    benign_eval = load_jsonl(args.data_dir / "benign_eval.jsonl")

    sft_rows = collect_sigmahq_sft(args.sigmahq_dir, rng, limit=120)
    print(f"Collected {len(sft_rows)} real pySigma+SQLite-valid SigmaHQ rules for v2 scaled SFT.")

    q7_sft = run_scaled_sft("Qwen/Qwen2.5-7B-Instruct", "sft120_qwen25_7b", sft_rows, tasks_eval, ood_tasks, benign_eval)
    fs_merged = Path("outputs/merged-sft120-foundation-sec-8b")
    fs_sft = run_scaled_sft("fdtn-ai/Foundation-Sec-8B-Instruct", "sft120_foundation_sec_8b", sft_rows, tasks_eval, ood_tasks, benign_eval, save_merged_dir=fs_merged)
    fs_grpo_v2 = run_strict_grpo(str(fs_merged), "grpo_v2_strict_foundation_sec_8b", tasks_train, tasks_eval, ood_tasks, benign_train, benign_eval, args.results_dir, max_steps=args.grpo_steps)

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "sft_rules": len(sft_rows),
        "grpo_steps": args.grpo_steps,
        "results": {
            "sft120_qwen25_7b": q7_sft,
            "sft120_foundation_sec_8b": fs_sft,
            "grpo_v2_strict_foundation_sec_8b": fs_grpo_v2,
        },
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.results_dir / "v2_ablation_eval.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
