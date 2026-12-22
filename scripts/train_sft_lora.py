#!/usr/bin/env python3
"""Clean bf16 SFT LoRA baseline trained on REAL SigmaHQ rules paired with training-only Windows events.

Zero synthetic data and zero leakage into `tasks_eval.jsonl` / `ood_evtx_tasks.jsonl`.
Provides a fair supervised fine-tuning baseline to compare directly against GRPO/RLVR.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows_splits import SYSTEM_PROMPT
from eval_baseline import load_jsonl, pick_matched_benign, summarize_scores
from sigma_rlvr.verifier import score_sigma_candidate


def index_sigmahq_rules(sigmahq_root: Path) -> dict[tuple[str, str], list[str]]:
    """Map (mitre_parent_lower, category_lower) -> list of verified SigmaHQ YAML rule strings."""
    idx: dict[tuple[str, str], list[str]] = {}
    for rf in sorted(sigmahq_root.rglob("*.yml")):
        try:
            txt = rf.read_text(encoding="utf-8", errors="replace").strip()
            doc = yaml.safe_load(txt)
        except Exception:
            continue
        if not isinstance(doc, dict) or "detection" not in doc or "logsource" not in doc:
            continue
        ls = doc.get("logsource") or {}
        cat = str(ls.get("category") or ls.get("service") or "").lower()
        if not cat:
            continue
        tags = [str(t).lower() for t in (doc.get("tags") or [])]
        for t in tags:
            m = re.search(r"attack\.(t\d{4})", t)
            if m:
                idx.setdefault((m.group(1), cat), []).append(txt)
    return idx


def build_sft_examples(tasks_train: list[dict[str, Any]], benign_train: list[dict[str, Any]], hq_idx: dict[tuple[str, str], list[str]], rng: random.Random) -> list[dict[str, Any]]:
    """Pair each training task with the highest-scoring REAL SigmaHQ rule on training events ONLY."""
    examples = []
    for t in tasks_train:
        mitre = t["mitre"].lower().split(".")[0]
        cands = hq_idx.get((mitre, t["category"].lower()), [])
        if not cands:
            continue
        sample_cands = rng.sample(cands, min(len(cands), 40))
        bpool = pick_matched_benign(benign_train, t["category"], cap=100)
        best_txt, best_rew = None, -9.0
        for rtxt in sample_cands:
            sc = score_sigma_candidate(rtxt, t["eval_events"], bpool, expected_mitre=t["mitre"])
            if sc.valid_pysigma and sc.sqlite_compiled and sc.reward > best_rew:
                best_txt, best_rew = rtxt, sc.reward
        # Only supervise on verified-good rules (positive F1 or clean compile)
        if best_txt and best_rew >= 0.15:
            examples.append({
                "task_id": t["task_id"],
                "reward": best_rew,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": t["prompt"]},
                    {"role": "assistant", "content": best_txt},
                ],
            })
    return examples


@torch.inference_mode()
def eval_hf_model(name: str, model: Any, tok: Any, tasks: list[dict[str, Any]], benign_eval: list[dict[str, Any]], max_new_tokens: int = 640) -> dict[str, Any]:
    scores = []
    t0 = time.perf_counter()
    for t in tasks:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": t["prompt"]}]
        pt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        inp = tok(pt, return_tensors="pt").to(model.device)
        out = model.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
        txt = tok.decode(out[0][inp["input_ids"].shape[1] :], skip_special_tokens=True)
        bpool = pick_matched_benign(benign_eval, t["category"])
        scores.append(score_sigma_candidate(txt, t["eval_events"], bpool, expected_mitre=t["mitre"]))
    return summarize_scores(name, scores, time.perf_counter() - t0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--sigmahq-dir", type=Path, default=Path.home() / "sigma-rlvr-rocm" / "real_data" / "sigmahq")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/sft-sigma-lora"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tasks_train = load_jsonl(args.data_dir / "tasks_train.jsonl")
    tasks_eval = load_jsonl(args.data_dir / "tasks_eval.jsonl")
    ood_tasks = load_jsonl(args.data_dir / "ood_evtx_tasks.jsonl") if (args.data_dir / "ood_evtx_tasks.jsonl").exists() else []
    benign_train = load_jsonl(args.data_dir / "benign_train.jsonl")
    benign_eval = load_jsonl(args.data_dir / "benign_eval.jsonl")

    hq_idx = index_sigmahq_rules(args.sigmahq_dir)
    sft_rows = build_sft_examples(tasks_train, benign_train, hq_idx, rng)
    print(f"Built {len(sft_rows)} verified SigmaHQ SFT pairs from {len(tasks_train)} train tasks (strictly train-only events).")
    if not sft_rows:
        raise SystemExit("No verified SigmaHQ SFT pairs matched training tasks.")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tokenize_ex(ex: dict[str, Any]) -> dict[str, Any]:
        pt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ft = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        pids = tok(pt, add_special_tokens=False)["input_ids"]
        fids = tok(ft, add_special_tokens=False, truncation=True, max_length=2048)["input_ids"]
        cut = min(len(pids), len(fids))
        lbls = [-100] * cut + fids[cut:]
        return {"input_ids": fids, "attention_mask": [1] * len(fids), "labels": lbls}

    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    ds = Dataset.from_list([tokenize_ex(e) for e in sft_rows])
    t0 = time.perf_counter()
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(args.out_dir),
            num_train_epochs=args.epochs,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=1.5e-4,
            lr_scheduler_type="cosine",
            warmup_steps=3,
            bf16=True,
            logging_steps=5,
            save_strategy="no",
            report_to="none",
        ),
        train_dataset=ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tok, pad_to_multiple_of=8, label_pad_token_id=-100),
    )
    tr_res = trainer.train()
    train_s = round(time.perf_counter() - t0, 1)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))

    model.config.use_cache = True
    model.eval()
    id_res = eval_hf_model("sft-lora [id_eval]", model, tok, tasks_eval, benign_eval)
    ood_res = eval_hf_model("sft-lora [ood_evtx]", model, tok, ood_tasks, benign_eval) if ood_tasks else {}

    args.results_dir.mkdir(parents=True, exist_ok=True)
    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": args.model,
        "sft_pairs": len(sft_rows),
        "epochs": args.epochs,
        "train_loss": round(float(tr_res.training_loss), 4),
        "train_time_s": train_s,
        "est_train_usd": round(train_s * 1.99 / 3600.0, 4),
        "id_eval": id_res,
        "ood_evtx": ood_res,
    }
    out_path = args.results_dir / "sft_lora_eval.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
