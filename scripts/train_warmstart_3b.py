#!/usr/bin/env python3
"""DeepSeek-R1 style cold-start SFT warm-up for Qwen2.5-3B-Instruct using real SigmaHQ rules.

Fixes the 3B RLVR cold-start collapse (0% UUIDv4 -> zero GRPO reward variance) without
touching held-out evaluation events (`tasks_eval.jsonl` / `ood_evtx_tasks.jsonl`).
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from sigma.rule import SigmaRule
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows_splits import SYSTEM_PROMPT
from eval_baseline import load_jsonl
from sigma_rlvr.verifier import compile_sigma_sqlite
from train_sft_lora import eval_hf_model


def main() -> None:
    rng = random.Random(42)
    sigmahq = Path("/workspace/real_data/sigmahq")
    tasks_eval = load_jsonl(Path("/workspace/data/tasks_eval.jsonl"))
    ood_tasks = load_jsonl(Path("/workspace/data/ood_evtx_tasks.jsonl"))
    benign_eval = load_jsonl(Path("/workspace/data/benign_eval.jsonl"))

    rule_examples: list[dict[str, Any]] = []
    all_yml = sorted(sigmahq.rglob("*.yml"))
    rng.shuffle(all_yml)
    for rf in all_yml:
        if len(rule_examples) >= 120:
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
            mitre_tags = [t for t in tags if re.match(r"attack\.t\d{4}", t)]
            if not cat or not mitre_tags:
                continue
            sr = SigmaRule.from_dict(doc)
            ok, _ = compile_sigma_sqlite(sr)
            if not ok:
                continue
            uuid.UUID(str(doc.get("id", "")))
            mitre = mitre_tags[0].replace("attack.", "").split(".")[0].upper()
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
            rule_examples.append({
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_p},
                    {"role": "assistant", "content": raw},
                ]
            })
        except Exception:
            continue

    print(f"Collected {len(rule_examples)} real pySigma+SQLite-valid SigmaHQ rules for 3B cold-start SFT.")

    base_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(base_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    def tok_ex(ex: dict[str, Any]) -> dict[str, Any]:
        pt = tok.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
        ft = tok.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
        pids = tok(pt, add_special_tokens=False)["input_ids"]
        fids = tok(ft, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"]
        cut = min(len(pids), len(fids))
        return {"input_ids": fids, "attention_mask": [1] * len(fids), "labels": [-100] * cut + fids[cut:]}

    m = AutoModelForCausalLM.from_pretrained(base_id, dtype=torch.bfloat16, device_map="auto")
    m.config.use_cache = False
    m = get_peft_model(
        m,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )
    ds = Dataset.from_list([tok_ex(e) for e in rule_examples])
    t0 = time.perf_counter()
    tr = Trainer(
        model=m,
        args=TrainingArguments(
            output_dir="/workspace/outputs/sft-warmstart-3b-lora",
            num_train_epochs=3,
            per_device_train_batch_size=4,
            gradient_accumulation_steps=2,
            learning_rate=2e-4,
            lr_scheduler_type="cosine",
            warmup_steps=4,
            bf16=True,
            logging_steps=10,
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
    id_res = eval_hf_model("sft_warmstart_3b [id_eval]", m, tok, tasks_eval, benign_eval)
    ood_res = eval_hf_model("sft_warmstart_3b [ood_evtx]", m, tok, ood_tasks, benign_eval)
    out_json = {
        "model": base_id,
        "sft_sigmahq_rules": len(rule_examples),
        "train_loss": round(float(tr_res.training_loss), 4),
        "train_time_s": train_s,
        "est_train_usd": round(train_s * 1.99 / 3600.0, 4),
        "id_eval": id_res,
        "ood_evtx": ood_res,
    }
    Path("/workspace/results/sft_warmstart_3b_eval.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")
    print("SFT WARMSTART 3B:", json.dumps(out_json, indent=2))

    merged_dir = "/workspace/outputs/merged-sft-warmstart-3b"
    merged = m.merge_and_unload()
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok.save_pretrained(merged_dir)
    print("Saved merged warmstart ->", merged_dir)


if __name__ == "__main__":
    main()
