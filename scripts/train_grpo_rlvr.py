#!/usr/bin/env python3
"""Native bf16 GRPO / RLVR post-training for verifiable Sigma detection rules (AMD MI300X).

Key features:
- Deterministic verifier reward: `pySigma` strict parse + `pysigma-backend-sqlite` compile
  + MITRE tag check + anti-cheat hygiene penalties + TP/FP replay against REAL Windows
  `OTRF` attacks and `NextronSystems/evtx-baseline` clean telemetry from the SAME category.
- Full step-level reward-hacking telemetry written to `results/grpo_step_log.jsonl`.
- Supports both colocated vLLM rollouts (`--use-vllm`) and standard HF generation fallback.
- Evaluates trained LoRA on unseen zip-split `tasks_eval.jsonl` + cross-dataset `ood_evtx_tasks.jsonl`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from build_windows_splits import SYSTEM_PROMPT
from eval_baseline import load_jsonl, pick_matched_benign
from sigma_rlvr.verifier import score_sigma_candidate
from train_sft_lora import eval_hf_model


def _completion_to_text(comp: Any) -> str:
    if isinstance(comp, list) and comp and isinstance(comp[-1], dict):
        return str(comp[-1].get("content", ""))
    if isinstance(comp, dict):
        return str(comp.get("content", ""))
    return str(comp or "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data-dir", type=Path, default=Path("data"))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/grpo-sigma-lora"))
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--run-name", default="grpo_7b")
    ap.add_argument("--max-steps", type=int, default=60)
    ap.add_argument("--num-generations", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty coefficient")
    ap.add_argument("--max-completion-length", type=int, default=560)
    ap.add_argument("--use-vllm", action="store_true", help="Enable colocated vLLM rollout acceleration")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    step_log_path = args.results_dir / f"{args.run_name}_step_log.jsonl"
    if step_log_path.exists():
        step_log_path.unlink()

    tasks_train = load_jsonl(args.data_dir / "tasks_train.jsonl")
    tasks_eval = load_jsonl(args.data_dir / "tasks_eval.jsonl")
    ood_tasks = load_jsonl(args.data_dir / "ood_evtx_tasks.jsonl") if (args.data_dir / "ood_evtx_tasks.jsonl").exists() else []
    benign_train = load_jsonl(args.data_dir / "benign_train.jsonl")
    benign_eval = load_jsonl(args.data_dir / "benign_eval.jsonl")

    # Pre-cache per-category benign training slices for fast deterministic reward calls
    benign_cache: dict[str, list[dict[str, Any]]] = {}
    for t in tasks_train:
        cat = t["category"]
        if cat not in benign_cache:
            benign_cache[cat] = pick_matched_benign(benign_train, cat, cap=120)

    train_records = [
        {
            "prompt": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": t["prompt"]},
            ],
            "task_id": t["task_id"],
            "mitre": t["mitre"],
            "category": t["category"],
            "eval_events_json": json.dumps(t["eval_events"]),
        }
        for t in tasks_train
    ]
    train_ds = Dataset.from_list(train_records)

    step_counter = {"n": 0}

    def sigma_rlvr_reward(completions: list[Any], **kwargs: Any) -> list[float]:
        step_counter["n"] += 1
        mitres = kwargs.get("mitre") or [""] * len(completions)
        cats = kwargs.get("category") or [""] * len(completions)
        ev_jsons = kwargs.get("eval_events_json") or ["[]"] * len(completions)

        rewards: list[float] = []
        batch_scores = []
        flag_counter: Counter[str] = Counter()

        for comp, mitre, cat, ej in zip(completions, mitres, cats, ev_jsons):
            txt = _completion_to_text(comp)
            atk_events = json.loads(ej)
            bpool = benign_cache.get(cat) or benign_train[:120]
            sc = score_sigma_candidate(txt, atk_events, bpool, expected_mitre=mitre)
            rewards.append(float(sc.reward))
            batch_scores.append(sc)
            flag_counter.update(sc.hack_flags)

        n = max(1, len(batch_scores))
        telemetry = {
            "call": step_counter["n"],
            "n": len(batch_scores),
            "mean_reward": round(sum(rewards) / n, 4),
            "max_reward": round(max(rewards), 4),
            "min_reward": round(min(rewards), 4),
            "valid_pysigma_pct": round(100 * sum(s.valid_pysigma for s in batch_scores) / n, 1),
            "sqlite_compile_pct": round(100 * sum(s.sqlite_compiled for s in batch_scores) / n, 1),
            "mitre_ok_pct": round(100 * sum(s.mitre_ok for s in batch_scores) / n, 1),
            "hack_flagged_pct": round(100 * sum(s.hack_flagged for s in batch_scores) / n, 1),
            "mean_f1": round(sum(s.f1 for s in batch_scores) / n, 1),
            "mean_recall": round(sum(s.recall for s in batch_scores) / n, 1),
            "mean_fpr": round(sum(s.fpr for s in batch_scores) / n, 2),
            "hack_flags": dict(flag_counter),
        }
        with step_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(telemetry) + "\n")
        if step_counter["n"] % 5 == 0 or step_counter["n"] == 1:
            print(
                f"  [GRPO call {telemetry['call']:3d}] r={telemetry['mean_reward']:+.3f} "
                f"pyS={telemetry['valid_pysigma_pct']:5.1f}% sql={telemetry['sqlite_compile_pct']:5.1f}% "
                f"F1={telemetry['mean_f1']:5.1f}% FPR={telemetry['mean_fpr']:4.2f}% "
                f"hack={telemetry['hack_flagged_pct']:4.1f}% flags={telemetry['hack_flags']}",
                flush=True,
            )
        return rewards

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    peft_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    import inspect

    grpo_kwargs: dict[str, Any] = {
        "output_dir": str(args.out_dir),
        "learning_rate": args.lr,
        "beta": args.beta,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 5,
        "max_steps": args.max_steps,
        "per_device_train_batch_size": 1,
        "gradient_accumulation_steps": args.num_generations,
        "num_generations": args.num_generations,
        "max_prompt_length": 1536,
        "max_completion_length": args.max_completion_length,
        "bf16": True,
        "logging_steps": 1,
        "save_strategy": "no",
        "report_to": "none",
        "seed": args.seed,
    }
    if args.use_vllm:
        grpo_kwargs["use_vllm"] = True
        grpo_kwargs["vllm_mode"] = "colocate"
    # TRL 1.20+ removed max_prompt_length from GRPOConfig; keep only supported kwargs
    supported = set(inspect.signature(GRPOConfig.__init__).parameters)
    grpo_kwargs = {k: v for k, v in grpo_kwargs.items() if k in supported}

    cfg = GRPOConfig(**grpo_kwargs)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    model.config.use_cache = False

    trainer = GRPOTrainer(
        model=model,
        processing_class=tok,
        reward_funcs=[sigma_rlvr_reward],
        args=cfg,
        train_dataset=train_ds,
        peft_config=peft_cfg,
    )

    print(f"Starting GRPO/RLVR run `{args.run_name}` on {len(train_ds)} real Windows tasks | model={args.model} | steps={args.max_steps} | G={args.num_generations} | use_vllm={args.use_vllm}")
    t0 = time.perf_counter()
    trainer.train()
    train_s = round(time.perf_counter() - t0, 1)

    trainer.model.save_pretrained(str(args.out_dir))
    tok.save_pretrained(str(args.out_dir))

    trainer.model.config.use_cache = True
    trainer.model.eval()
    id_res = eval_hf_model(f"{args.run_name} [id_eval]", trainer.model, tok, tasks_eval, benign_eval)
    ood_res = eval_hf_model(f"{args.run_name} [ood_evtx]", trainer.model, tok, ood_tasks, benign_eval) if ood_tasks else {}

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_name": args.run_name,
        "model": args.model,
        "max_steps": args.max_steps,
        "num_generations": args.num_generations,
        "lr": args.lr,
        "beta": args.beta,
        "use_vllm": args.use_vllm,
        "train_time_s": train_s,
        "est_train_usd": round(train_s * 1.99 / 3600.0, 4),
        "step_log": str(step_log_path),
        "id_eval": id_res,
        "ood_evtx": ood_res,
    }
    out_path = args.results_dir / f"{args.run_name}_eval.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
