---
language:
  - en
license: apache-2.0
tags:
  - cybersecurity
  - sigma-rules
  - grpo
  - rlvr
  - rocm
  - amd-mi300x
  - pysigma
base_model:
  - Qwen/Qwen2.5-3B-Instruct
  - Qwen/Qwen2.5-7B-Instruct
  - fdtn-ai/Foundation-Sec-8B-Instruct
datasets:
  - SigmaHQ/sigma
  - OTRF/Security-Datasets
  - NextronSystems/evtx-baseline
  - sbousseaden/EVTX-ATTACK-SAMPLES
---

# Model Card: `sigma-rlvr-rocm` (GRPO / SFT Sigma Rule Checkpoints)

## Model Summary
Experimental LoRA SFT and GRPO/RLVR post-trained checkpoints for authoring Windows Sigma YAML detection rules, trained and evaluated on **1x AMD Instinct MI300X (`191.7 GB` HBM3, `ROCm 10.2`)** against a deterministic `pysigma==2.5.0` + `pysigma-backend-sqlite==2.3.0` verifier and anti-cheat hygiene audit.

- **Base models:** `Qwen/Qwen2.5-3B-Instruct` (Apache 2.0), `Qwen/Qwen2.5-7B-Instruct` (Apache 2.0), `fdtn-ai/Foundation-Sec-8B-Instruct` (verify upstream license before commercial use).
- **Precision & stack:** Native `bfloat16`, `torch 2.14.0+rocm10.2.0`, `transformers 5.19.0`, `peft 0.22.0`, `trl 1.20.0`.
- **Total active GPU compute (v1–v3):** `~$5.4` at `$1.99/GPU/hr` (`$4.52` v1 + `$0.63` v2 + `$0.035` v3 train).

## Intended Use & Out-of-Scope Use
- **Intended use:** Offline research and human-in-the-loop Sigma rule drafting paired with deterministic `pySigma` compilation, event replay, and SOC analyst review.
- **Out-of-scope use:** Never auto-deploy generated rules directly into production SIEM alerting without event replay against your own environment's benign logs and human verification.

## Training & Evaluation Data Provenance
Zero synthetic attack logs or OS-format shortcuts:
- **Train attacks (`42` tasks):** `OTRF/Security-Datasets` Windows recordings, globally deduplicated by `.zip` filename (`zip_overlap = 0` with eval; caught duplicate `empire_wmic_add_user_backdoor.zip`).
- **Held-out ID eval (`28` tasks; `24` in v3 noise-cleaned split):** Unseen `OTRF` recordings.
- **Cross-dataset OOD eval (`12` tasks):** `sbousseaden/EVTX-ATTACK-SAMPLES`.
- **Host-OS-disjoint benign baseline:** `NextronSystems/evtx-baseline` `v0.8.5` (`1,418` Win10 client train events -> `1,471` Win2022 AD + Server eval events).
- **Warm-start / scaled SFT rules:** Up to `120` real `pySigma`+SQLite-valid `SigmaHQ/sigma` YAML rules.

## Quantitative Evaluation Summary (MI300X, Native `bf16`)

| Checkpoint | Split | `pySigma` Valid | SQLite Compile | Macro F1 | Micro F1 | TP / FP | FPR | Train Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `Qwen2.5-3B` Warm-Start+GRPO | ID (`28`) / OOD (`12`) | `42.9%` / `25.0%` | `39.3%` / `25.0%` | `4.8%` / `5.6%` | `6.6%` / `10.9%` | `14/61` / `9/60` | `1.76%` / `4.41%` | `$0.731` |
| `Qwen2.5-7B` GRPO v1 (`50` steps) | ID (`28`) / OOD (`12`) | `96.4%` / `75.0%` | `53.6%` / `33.3%` | `2.1%` / `0.0%` | `2.3%` / `0.0%` | `4/0` / `0/0` | `0.00%` / `0.00%` | `$0.395` |
| `Qwen2.5-7B` SFT-120 (v2) | OOD (`12`) | `66.7%` | `66.7%` | **`13.9%`** | **`15.4%`** | **`8 / 0`** | **`0.00%`** | `$0.020` |
| `Foundation-Sec-8B` GRPO v2 (strict FP) | ID (`28`) / OOD (`12`) | `75.0%` / `75.0%` | `75.0%` / `75.0%` | **`11.2%`** / `6.6%` | **`14.8%`** / `8.0%` | `41/162` / `4/0` | `4.69%` / **`0.00%`** | `$0.592` |
| `Qwen2.5-7B` SFT-120 (v3 clean) | Clean ID (`24`) | `75.0%` | `75.0%` | `12.1%` | `8.5%` | `7 / 0` | `0.00%` | `$0.018` |
| `Foundation-Sec-8B` SFT-120 (v3 clean) | Clean OOD (`12`) | `75.0%` | `75.0%` | `9.5%` | `10.1%` | `5 / 0` | `0.00%` | `$0.017` |

## Known Failure Modes & Limitations
1. **Cold-start collapse on `3B`:** Pure cold-start GRPO on `Qwen2.5-3B` stayed stuck at `-0.700` reward (`frac_reward_zero_std = 1.0`) because every rollout failed UUID validation simultaneously; `26.2s` of `SigmaHQ` SFT was required to unlock RLVR learning.
2. **Mid-training reward hacking:** Anti-cheat flagged `wildcard_spam` (`33.3%` of rollouts at step `32` on `Foundation-Sec-8B`) and `envelope_only_no_behavior` (`16.7%` at step `48` on `Qwen2.5-7B`).
3. **Dotted condition SQLite gap:** `Qwen2.5-7B` GRPO v1 emitted dotted conditions (`condition: selection.CommandLine`) that `SigmaRule.from_dict()` accepts lazily but `pysigma-backend-sqlite` rejects (`SigmaConditionError`).
4. **Low absolute recall on unseen captures:** Even real community `SigmaHQ/sigma` rules scored `4.6%–4.86%` macro F1 on the same splits, reflecting broad multi-event OTRF recordings and registry telemetry noise.
