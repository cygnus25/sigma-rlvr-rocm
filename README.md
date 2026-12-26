# sigma-rlvr-rocm

Verifiable-reward **GRPO / RLVR** post-training for Sigma detection rule authoring on **real Windows telemetry** (AMD Instinct MI300X, `ROCm 10.2`, `torch 2.14.0+rocm10.2.0`, `transformers 5.19.0`, `peft 0.22.0`, `trl 1.20.0`, native `bf16`). See [MODEL_CARD.md](MODEL_CARD.md) for base-model licenses, training provenance, and failure modes.

![Verifiable-reward GRPO for Sigma rules: schema vs recall and reward hacks](assets/sigma-rlvr-findings.jpg)

## What This Fixed (vs. Earlier Repos)
1. **Real `pySigma` structured matching (`pysigma==2.5.0` + `pysigma-backend-sqlite==2.3.0`)** instead of flattened string matching, so real community `SigmaHQ/sigma` rules compile and fire (`0.0%` -> `57.1%` F1 on `proc_access_win_lsass_dump_keyword_image.yml`, `50.0%` F1 on `proc_creation_win_hktl_rubeus.yml`, `0.0%` FPR).
2. **Zero OS-format shortcut:** Attacks (`OTRF/Security-Datasets`, deduplicated globally and split strictly by `.zip` archive; `zip_overlap = 0`) and clean negatives (`NextronSystems/evtx-baseline` `v0.8.5`, host-OS-disjoint: Win10 client for train, Win2022 AD + Server for held-out eval) share the exact same structured JSON schema. Cross-dataset OOD eval uses `sbousseaden/EVTX-ATTACK-SAMPLES`.
3. **WFP `5156` verifier fix:** Preserves `SourceAddress`, `DestAddress`, `Application`, and `DestPort` alongside canonical SigmaHQ aliases (`SourceIp`, `DestinationIp`, `Image`, `DestinationPort`).
4. **Real dataset bug caught automatically:** `assert not overlap` caught `empire_wmic_add_user_backdoor.zip` duplicated across multiple OTRF tactic folders; deduplicated globally before splitting.

## Verified Dataset Split (`data/split_manifest.json`)
- **Train tasks:** `42` OTRF recordings (`23` `process_creation`, `19` `registry_event`) across 6 tactics (`credential_access`, `defense_evasion`, `discovery`, `execution`, `lateral_movement`, `persistence`).
- **Held-out ID eval tasks:** `28` unseen OTRF recordings (`11` `process_creation`, `16` `registry_event`, `1` `ps_script`).
- **Cross-dataset OOD eval tasks:** `12` `EVTX-ATTACK-SAMPLES` captures (`6` `process_creation`, `3` `process_access`, `2` `network_connection`, `1` `image_load`).
- **Benign Windows baseline:** `1,418` Win10 client events (train) vs. `1,471` Win2022 AD + Server events (eval), matched by category during replay.
- **Community rule reference:** `2,017` `SigmaHQ/sigma` YAML rules (incl. `rules/windows/process_access`).

## Results Summary (MI300X, native `bf16`)

### Held-out ID Eval (`n = 28` unseen OTRF recordings vs. Win2022 benign)
| Variant | `pySigma` Valid | SQLite Compile | MITRE Tag | Macro F1 | Micro F1 | TP / FP | FPR | Hack Flagged | Mean Reward | Train Cost |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigmaHQ/sigma` (best of up to 120) | `100.0%` | `100.0%` | `100.0%` | `4.6%` | n/a | `3/28` hit | `0.00%` | n/a | n/a | n/a |
| `Qwen2.5-3B-Instruct` Base | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.700` | n/a |
| `Qwen2.5-3B-Instruct` GRPO (cold-start, 60 steps) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.700` | `$0.814` |
| `Qwen2.5-3B-Instruct` Warm-Start SFT (120 SigmaHQ) | `42.9%` | `39.3%` | `42.9%` | `5.3%` | `9.4%` | `24 / 136` | `3.93%` | `3.6%` | `-0.442` | `$0.015` |
| `Qwen2.5-3B-Instruct` **Warm-Start + GRPO (40 steps)** | `42.9%` | `39.3%` | `42.9%` | `4.8%` | `6.6%` | `14 / 61` | `1.76%` | `3.6%` | `-0.456` | `$0.716` |
| `Qwen2.5-7B-Instruct` Base | `10.7%` | `3.6%` | `10.7%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.668` | n/a |
| `Qwen2.5-7B-Instruct` SFT (3 pairs) | `64.3%` | `39.3%` | `60.7%` | `4.1%` | `8.7%` | `16 / 0` | `0.00%` | `0.0%` | `-0.282` | `$0.003` |
| `Qwen2.5-7B-Instruct` **GRPO (50 steps)** | **`96.4%`** | `53.6%` | **`96.4%`** | `2.1%` | `2.3%` | `4 / 0` | `0.00%` | `0.0%` | `-0.110` | `$0.395` |
| `Foundation-Sec-8B-Instruct` Base | `92.9%` | `92.9%` | `92.9%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `+0.032` | n/a |
| `Foundation-Sec-8B-Instruct` SFT (3 pairs) | `85.7%` | `85.7%` | `85.7%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.014` | `$0.003` |
| `Foundation-Sec-8B-Instruct` **GRPO (50 steps)** | **`96.4%`** | **`96.4%`** | **`96.4%`** | `2.3%` | `1.1%` | `2 / 0` | `0.00%` | `0.0%` | **`+0.085`** | `$0.368` |
| `Qwen2.5-72B-Instruct` Ceiling | `71.4%` | `71.4%` | `71.4%` | **`5.7%`** | **`10.8%`** | `20 / 2` | `0.06%` | `0.0%` | `-0.120` | n/a |

### Cross-Dataset OOD Eval (`n = 12` `EVTX-ATTACK-SAMPLES` vs. Win2022 benign)
| Variant | `pySigma` Valid | SQLite Compile | Macro F1 | Micro F1 | TP / FP | FPR | Hack Flagged | Mean Reward |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `SigmaHQ/sigma` (best of up to 120) | `100.0%` | `100.0%` | `4.8%` | n/a | `1/12` hit | `0.00%` | n/a | n/a |
| `Qwen2.5-3B-Instruct` Base | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.700` |
| `Qwen2.5-3B-Instruct` GRPO (cold-start, 60 steps) | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.700` |
| `Qwen2.5-3B-Instruct` Warm-Start SFT (120 SigmaHQ) | `41.7%` | `41.7%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.442` |
| `Qwen2.5-3B-Instruct` **Warm-Start + GRPO (40 steps)** | `25.0%` | `25.0%` | `5.6%` | `10.9%` | `9 / 60` | `4.41%` | `0.0%` | `-0.586` |
| `Qwen2.5-7B-Instruct` Base | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.700` |
| `Qwen2.5-7B-Instruct` SFT (3 pairs) | `50.0%` | `33.3%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.375` |
| `Qwen2.5-7B-Instruct` **GRPO (50 steps)** | `75.0%` | `33.3%` | `0.0%` | `0.0%` | `0 / 0` | `0.00%` | `0.0%` | `-0.288` |
| `Foundation-Sec-8B-Instruct` Base | **`100.0%`** | **`100.0%`** | `2.8%` | `2.1%` | `1 / 0` | `0.00%` | `0.0%` | **`+0.115`** |
| `Foundation-Sec-8B-Instruct` SFT (3 pairs) | `91.7%` | `91.7%` | `5.2%` | `4.1%` | `2 / 0` | `0.00%` | `0.0%` | `+0.061` |
| `Foundation-Sec-8B-Instruct` GRPO (50 steps) | **`100.0%`** | **`100.0%`** | `0.9%` | `5.2%` | `4 / 54` | `3.96%` | **`8.3%`** (`wildcard_spam`) | `+0.037` |
| `Qwen2.5-72B-Instruct` Ceiling | `91.7%` | `91.7%` | **`8.3%`** | **`11.8%`** | `6 / 0` | `0.00%` | `0.0%` | `+0.096` |

## Key Findings (Evidence-Only)
1. **Schema compliance and threat recall are separate axes.** Zero-shot `Qwen2.5-7B-Instruct` failed `pySigma` on `23/28` ID and `12/12` OOD tasks due to **`SigmaIdentifierError: Sigma rule identifier must be an UUID`**. Even `Qwen2.5-72B-Instruct` hit the exact same UUID error on `6/28` ID and `1/12` OOD tasks. Domain-specialized `Foundation-Sec-8B-Instruct` had **0 UUID errors** across all 40 tasks (`92.9%` ID / `100.0%` OOD compile).
2. **`$0.40` of GRPO beats `72B` on strict schema compliance.** After 50 GRPO steps (`$0.395`), `Qwen2.5-7B` jumped from `10.7% -> 96.4%` ID `pySigma` validity (`+85.7 pp`, beating `72B`'s `71.4%` by `+25.0 pp`) and `0.0% -> 75.0%` OOD. `Foundation-Sec-8B + GRPO` (`$0.368`) hit `96.4%` ID and `100.0%` OOD `pySigma` & SQLite compilation (`+0.085` mean ID reward vs. `-0.120` for `72B`).
3. **Scale still wins on recall and F1.** `Qwen2.5-72B` led F1 on both splits (`5.7%` macro / `10.8%` micro ID; `8.3%` macro / `11.8%` micro OOD), driven by `registry_event` (`10.0%` mean F1, `20` TP / `2` FP) and `network_connection` (`50.0%` mean F1, `6` TP / `0` FP on OOD EVTX).
4. **Anti-cheat caught two real RLVR reward hacks mid-training:**
   - `grpo_foundation_sec_8b` step `32`: `wildcard_spam` (`33.3%` of rollouts); final OOD eval still had `8.3%` flagged rules causing `54` FPs (`3.96%` FPR).
   - `grpo_qwen25_7b` step `48`: `envelope_only_no_behavior` (`16.7%` of rollouts).
5. **Cold-start collapse vs. warm-start SFT -> GRPO on `3B` (`Q4_K_M` GGUF, `1.8 GB`):**
   - Pure cold-start GRPO on `Qwen2.5-3B` (`$0.814`) stayed stuck at `r = -0.700` (`frac_reward_zero_std = 1.0`, `0.0%` `pySigma`) because every rollout failed UUID validation simultaneously.
   - `26.2s` (`$0.015`) of warm-start SFT on `120` real `pySigma`+SQLite-valid `SigmaHQ` rules unlocked `42.9%` ID / `41.7%` OOD `pySigma` validity and `9.4%` ID micro F1 (`24` TP / `136` FP, `3.93%` FPR).
   - Following warm-start SFT with 40 GRPO steps cut ID false positives by more than half (`136 -> 61`, FPR `3.93% -> 1.76%`, precision `15.0% -> 18.7%`) and lifted cross-dataset OOD EVTX from `0.0% -> 5.6%` macro / `10.9%` micro F1 (`9` TP / `60` FP). Quantized via `llama.cpp` to `1,834.8 MiB` `Q4_K_M` for offline CPU deployment in `sigma-copilot-local`.

## v2 Ablation: Scaled `SFT-120` + Strict-FP `GRPO v2` (2026-12-24)

Raw output: [results/v2_ablation_eval.json](results/v2_ablation_eval.json) and [results/grpo_v2_strict_foundation_sec_8b_step_log.jsonl](results/grpo_v2_strict_foundation_sec_8b_step_log.jsonl) (`scripts/run_v2_ablation.py`).
Fixes v1's tiny `n=3` SFT pilot by scaling both `Qwen2.5-7B` and `Foundation-Sec-8B` to **`120` real `pySigma`+SQLite-valid `SigmaHQ` rules**, then runs 40 GRPO steps with a stricter FP penalty (`0.85 * min(1.0, fpr * 10.0)`) and tightened wildcard anti-cheat.

| Variant | Split | `pySigma` | SQLite | Macro F1 | Micro F1 | TP / FP | FPR | Hack Flagged | Mean Reward | Train Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: | ---: |
| `sft120_qwen25_7b` | ID (`28`) | `60.7%` | `60.7%` | `1.8%` | `3.8%` | `8 / 68` | `1.97%` | `10.7%` | `-0.324` | `$0.020` (`35.6s`) |
| `sft120_qwen25_7b` | OOD (`12`) | `66.7%` | `66.7%` | **`13.9%`** | **`15.4%`** | **`8 / 0`** | **`0.00%`** | `8.3%` | `-0.115` | `$0.020` |
| `sft120_foundation_sec_8b` | ID (`28`) | `60.7%` | `60.7%` | `6.5%` | `12.1%` | `33 / 163` | `4.72%` | `3.6%` | `-0.236` | `$0.018` (`33.0s`) |
| `sft120_foundation_sec_8b` | OOD (`12`) | `66.7%` | `66.7%` | `6.6%` | `8.0%` | `4 / 0` | **`0.00%`** | `16.7%` | `-0.162` | `$0.018` |
| **`grpo_v2_strict_foundation_sec_8b`** | ID (`28`) | **`75.0%`** | **`75.0%`** | **`11.2%`** | **`14.8%`** | **`41 / 162`** | `4.69%` | `3.6%` | **`-0.083`** | `$0.592` (`1,070.3s`) |
| **`grpo_v2_strict_foundation_sec_8b`** | OOD (`12`) | **`75.0%`** | **`75.0%`** | `6.6%` | `8.0%` | `4 / 0` | **`0.00%`** | `16.7%` | **`-0.095`** | `$0.592` |

**v2 Takeaways:**
- **`grpo_v2_strict_foundation_sec_8b` beat `Qwen2.5-72B` on ID F1:** `11.2%` macro / `14.8%` micro (`41` TP) vs. `72B`'s `5.7%` macro / `10.8%` micro (`20` TP), and eliminated v1's OOD false positives (`54 -> 0` FPs, `3.96% -> 0.00%` FPR, `100.0%` precision).
- **`sft120_qwen25_7b` achieved the highest OOD EVTX F1 of any model tested:** `13.9%` macro / `15.4%` micro (`8/0` TP/FP, `0.00%` FPR), beating `72B`'s `8.3%` macro / `11.8%` micro.
- **Anti-cheat trade-off:** Stricter wildcard detection caught short-token/wildcard rules (`16.7%` flagged on OOD) even when those rules produced `0` FPs, demonstrating that syntax/hygiene heuristics are conservative by design.

## v3 Noise-Cleaned OTRF Eval (`scripts/run_v3_clean_eval.py`)

Raw output: [results/v3_clean_eval.json](results/v3_clean_eval.json). Filters routine OS background processes (`vssvc.exe`, `Explorer.EXE`, `svchost.exe`, `SearchIndexer.exe`, `RuntimeBroker.exe`, `dllhost.exe`, etc., unless paired with suspicious command lines) out of OTRF attack slices (`28 -> 24` ID tasks; `12` OOD tasks) and re-evaluates `SigmaHQ` plus scaled `SFT-120` models (`Qwen2.5-7B`: `32.9s / $0.0182` train; `Foundation-Sec-8B`: `29.9s / $0.0165` train).

| Variant | Split | `pySigma` | SQLite | Macro F1 | Micro F1 | TP / FP | FPR | Hack Flagged | Mean Reward |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `SigmaHQ/sigma` (best match) | Clean ID (`24`) | `100.0%` | `100.0%` | `4.86%` | n/a | `2/24` hit | `0.00%` | n/a | n/a |
| `SigmaHQ/sigma` (best match) | Clean OOD (`12`) | `100.0%` | `100.0%` | `4.76%` | n/a | `1/12` hit | `0.00%` | n/a | n/a |
| **`v3_clean_sft120_qwen7b`** | **Clean ID (`24`)** | **`75.0%`** | **`75.0%`** | **`12.1%`** | `8.5%` | **`7 / 0`** | **`0.00%`** | `4.2%` | `-0.0938` |
| `v3_clean_sft120_qwen7b` | Clean OOD (`12`) | **`83.3%`** | **`83.3%`** | `1.0%` | `6.7%` | `7 / 109` | `8.00%` | `0.0%` | `-0.0685` |
| `v3_clean_sft120_fsec8b` | Clean ID (`24`) | `50.0%` | `50.0%` | `2.8%` | `8.4%` | `7 / 2` | `0.07%` | `0.0%` | `-0.2915` |
| **`v3_clean_sft120_fsec8b`** | **Clean OOD (`12`)** | `75.0%` | `75.0%` | **`9.5%`** | **`10.1%`** | **`5 / 0`** | **`0.00%`** | `16.7%` | `-0.0789` |

**v3 Audit Notes:**
- Cleaning routine OS processes nudged `SigmaHQ` ID macro F1 only slightly (`4.6% -> 4.86%`, `2/24` hit), showing low F1 is not purely background-process noise; broad `registry_event` and cross-recording generalization remain genuinely hard.
- `v3_clean_sft120_qwen7b` hit `12.1%` macro F1 on Clean ID with `0` false positives (`7/0`, `0.00%` FPR), while `v3_clean_sft120_fsec8b` hit `9.5%` macro / `10.1%` micro F1 on Clean OOD with `0` false positives (`5/0`, `0.00%` FPR).
- **Local SQLite gap root cause (v1 `grpo_qwen25_7b`):** Audited generated rules locally and confirmed the `pySigma`-valid (`96.4%`) vs. SQLite-compile (`53.6%`) gap came from dotted conditions (`condition: selection.CommandLine`), which `SigmaRule.from_dict()` accepts lazily but `pysigma-backend-sqlite` rejects with `SigmaConditionError: Expected end of text, found '.'`. Tightened `anti_cheat.py` had `0` false flags on `base_foundation_sec_8b` and `ceiling_qwen25_72b`.

## Honest Limitations & Confounders
- **Background noise inside OTRF recordings:** Inspection of `tasks_eval.jsonl` showed non-attack events (e.g. `vssvc.exe`, `Explorer.EXE` registry writes) inside some OTRF `registry_event` archives, which lowers achievable recall for both community `SigmaHQ` rules (`3/28` ID hit) and LLMs.
- **Small SFT baseline (`n = 3`):** Only 3 of 42 training tasks had a verified `SigmaHQ` rule scoring `>= 0.15` reward on training events, so the SFT LoRA rows are tiny-sample pilots (`5.9s` train time).
- **Compute footprint:** Active train/eval GPU compute totaled `$4.52` across all 11 model runs (`3B` base + cold-start GRPO + warm-start SFT + warm-start GRPO: `$2.82`; `7B` + `Foundation-Sec-8B` + `72B`: `$1.70`, including HF eval time).

## Local CPU Verification
```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -e ".[dev]"
.venv\Scripts\python.exe -m pytest -v
```
8/8 unit tests pass locally (`0.41s`) using harmless synthetic dicts only. Real `.evtx`/`.zip` datasets are downloaded exclusively on Linux via `scripts/fetch_datasets.sh`.

## Reproducing on MI300X (`ROCm 10.2`)
```bash
bash scripts/run_mi300x.sh          # full pipeline (adds RUN_72B=1 for 72B ceiling)
```
Note: `rocm/vllm:latest` contains `torch`, `transformers`, `peft`, `datasets`, and `vllm`. Install `pysigma`, `pysigma-backend-sqlite`, `python-evtx`, and `--no-deps trl` into `/workspace/.pydeps` and prepend `PYTHONPATH=/workspace/.pydeps:/workspace/src` to avoid modifying base container packages.
