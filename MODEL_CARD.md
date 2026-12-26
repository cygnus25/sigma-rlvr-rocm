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
  - ml-bom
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

## 1. Model & Base-Checkpoint Inheritance
Experimental LoRA SFT and GRPO/RLVR post-trained checkpoints for authoring Windows Sigma YAML detection rules, trained on **1x AMD Instinct MI300X (`191.7 GB` HBM3, `ROCm 10.2`)** against a deterministic `pysigma==2.5.0` + `pysigma-backend-sqlite==2.3.0` verifier and anti-cheat hygiene audit.

- **Base checkpoints & licenses:**
  - `Qwen/Qwen2.5-3B-Instruct` — [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE)
  - `Qwen/Qwen2.5-7B-Instruct` — [Apache 2.0](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/blob/main/LICENSE)
  - `fdtn-ai/Foundation-Sec-8B-Instruct` — [Apache 2.0](https://huggingface.co/fdtn-ai/Foundation-Sec-8B-Instruct/blob/main/LICENSE) (Llama 3.1 derivative; review upstream terms before commercial use)
- **Weight serialization format:** LoRA adapters saved in **`safetensors`** (no untrusted Python `.pkl` pickle weights); CPU export quantized to **`GGUF` (`Q4_K_M`)** via `llama.cpp`.
- **Inheritance risk disclosure:** Fine-tuning changes task formatting and detection recall, **not** the inherited web-scale pre-training weights of upstream base checkpoints. Any upstream vulnerabilities, memorized artifacts, or safety erosion from fine-tuning remain inherited and are not eliminated by LoRA/GRPO.
- **Training stack & compute:** Native `bfloat16`, `torch 2.14.0+rocm10.2.0`, `transformers 5.19.0`, `peft 0.22.0`, `trl 1.20.0`. Total active GPU compute (`v1–v3`): `~$5.4` at `$1.99/GPU/hr`.

## 2. ML-BOM, Data Provenance & PII Filtering
All training and evaluation datasets are public defensive security corpora collected on Linux between `2026-12-22` and `2026-12-25` (zero web scraping, zero private corporate logs, zero synthetic attack data):

| Dataset | Role & Split | Collection / Version | Upstream Licence | Modifications & Deduplication |
| :--- | :--- | :--- | :--- | :--- |
| [SigmaHQ/sigma](https://github.com/SigmaHQ/sigma) | Warm-start / scaled SFT (`120` rules) + `2,017` baseline reference rules | Cloned `2026-12-22` | [DRL 1.1](https://github.com/SigmaHQ/sigma/blob/master/LICENSE.Detection.Rules.md) | Filtered strictly to rules passing `pySigma` + `SQLite` compilation |
| [OTRF/Security-Datasets](https://github.com/OTRF/Security-Datasets) | `42` train / `28` ID eval (`24` in v3 clean) | Cloned `2026-12-22` | [GPL-3.0](https://github.com/OTRF/Security-Datasets/blob/master/LICENSE) | Globally deduplicated by `.zip` filename (`zip_overlap = 0`; removed cross-tactic duplicate `empire_wmic_add_user_backdoor.zip`); v3 filtered routine OS background processes |
| [NextronSystems/evtx-baseline](https://github.com/NextronSystems/evtx-baseline) | Benign baseline: `1,418` Win10 train -> `1,471` Win2022 AD+Server eval | Release `v0.8.5` | [MIT](https://github.com/NextronSystems/evtx-baseline/blob/main/LICENSE) | Host-OS-disjoint split; normalized to identical Sigma JSON schema |
| [sbousseaden/EVTX-ATTACK-SAMPLES](https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES) | Cross-dataset OOD eval (`12` captures) | Cloned `2026-12-22` | [MIT](https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES/blob/master/LICENSE) | Held out strictly for OOD evaluation (never trained on) |

- **PII & secrets filtering:** No human user emails, real employee identities, or production credentials were ingested. All telemetry originates from public synthetic/lab Windows attack ranges (`OTRF`, `evtx-baseline`, `EVTX-ATTACK-SAMPLES`). Real `.evtx`/`.zip` files are excluded from git via `.gitignore`.

## 3. Post-Training Compression & Quantization Transparency
- **GPU adapters (`7B`, `8B`):** Evaluated in native **`bfloat16`** with zero pruning or quantization.
- **CPU export (`sigma-rlvr-3b`):** Merged `Qwen2.5-3B` warm-start+GRPO `bfloat16` weights (`~5.8 GB`) were quantized via `llama.cpp` to **`Q4_K_M` GGUF (`1,840.5 MiB` / `1.80 GiB`, SHA-256 `669eba162a9349e8bf5cf29ebb8f0f76461fa580aa2750fe09716b629dd1645c`)**. Because 4-bit quantization can degrade rule semantics compared to `bf16` evaluation, the quantized artifact was separately re-benchmarked live on CPU (documented in `sigma-copilot-local/MODEL_CARD.md`).

## 4. Intended Use & Out-of-Scope Use
- **Intended use:** Offline detection-engineering research and human-in-the-loop Sigma YAML drafting paired with deterministic `pySigma` compilation, event replay, and SOC analyst review.
- **Out-of-scope use:** Never auto-deploy generated rules directly into production SIEM alerting without replaying against your environment's benign telemetry and verifying logic manually.

## 5. Quantitative Evaluation & Adversarial Audit (MI300X, Native `bf16`)

| Checkpoint | Split | `pySigma` Valid | SQLite Compile | Macro F1 | Micro F1 | TP / FP | FPR | Train Cost |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: |
| `Qwen2.5-3B` Warm-Start+GRPO | ID (`28`) / OOD (`12`) | `42.9%` / `25.0%` | `39.3%` / `25.0%` | `4.8%` / `5.6%` | `6.6%` / `10.9%` | `14/61` / `9/60` | `1.76%` / `4.41%` | `$0.731` |
| `Qwen2.5-7B` GRPO v1 (`50` steps) | ID (`28`) / OOD (`12`) | `96.4%` / `75.0%` | `53.6%` / `33.3%` | `2.1%` / `0.0%` | `2.3%` / `0.0%` | `4/0` / `0/0` | `0.00%` / `0.00%` | `$0.395` |
| `Qwen2.5-7B` SFT-120 (v2) | OOD (`12`) | `66.7%` | `66.7%` | **`13.9%`** | **`15.4%`** | **`8 / 0`** | **`0.00%`** | `$0.020` |
| `Foundation-Sec-8B` GRPO v2 (strict FP) | ID (`28`) / OOD (`12`) | `75.0%` / `75.0%` | `75.0%` / `75.0%` | **`11.2%`** / `6.6%` | **`14.8%`** / `8.0%` | `41/162` / `4/0` | `4.69%` / **`0.00%`** | `$0.592` |
| `Qwen2.5-7B` SFT-120 (v3 clean) | Clean ID (`24`) | `75.0%` | `75.0%` | `12.1%` | `8.5%` | `7 / 0` | `0.00%` | `$0.018` |
| `Foundation-Sec-8B` SFT-120 (v3 clean) | Clean OOD (`12`) | `75.0%` | `75.0%` | `9.5%` | `10.1%` | `5 / 0` | `0.00%` | `$0.017` |

## 6. Bias Assessment, Limitations & Known Failure Modes
- **Corpus & domain skew:** Training and evaluation cover **English Windows lab telemetry only** (`process_creation`, `registry_event`, `ps_script`, `process_access`, `network_connection`), heavily skewed toward Atomic Red Team / Empire lab simulations. Models do not cover Linux, macOS, cloud IAM, or organization-specific enterprise EDR telemetry.
- **Cold-start collapse on `3B`:** Pure cold-start GRPO on `Qwen2.5-3B` stayed stuck at `-0.700` reward (`frac_reward_zero_std = 1.0`) because every rollout failed UUID validation simultaneously; `26.2s` of `SigmaHQ` SFT was required first.
- **Mid-training reward hacking:** Deterministic `anti_cheat.py` caught `wildcard_spam` (`33.3%` at step `32` on `Foundation-Sec-8B`) and `envelope_only_no_behavior` (`16.7%` at step `48` on `Qwen2.5-7B`).
- **Dotted condition SQLite gap:** `Qwen2.5-7B` GRPO v1 emitted dotted conditions (`condition: selection.CommandLine`) accepted lazily by `SigmaRule.from_dict()` but rejected by `pysigma-backend-sqlite` (`SigmaConditionError`).
- **Low absolute recall:** Even community `SigmaHQ/sigma` rules scored `4.6%–4.86%` macro F1 on the same splits, reflecting broad multi-event recordings and registry noise.

## 7. Licence
Repository code is released under [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0) (matching upstream `Qwen2.5` base weights; consult individual dataset licences in Section 2 before redistributing derived artifacts).
