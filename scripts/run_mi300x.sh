#!/usr/bin/env bash
# End-to-end MI300X ROCm 10.2 driver for sigma-rlvr-rocm.
# Uses amd-smi (rocm-smi is deprecated on ROCm 10.2) and tracks wall-clock cost ($1.99/hr).
set -euo pipefail

REPO_DIR="${REPO_DIR:-$HOME/sigma-rlvr-rocm}"
cd "$REPO_DIR"

RUN_BASELINES="${RUN_BASELINES:-1}"
RUN_72B="${RUN_72B:-0}"
RUN_SEC_MODEL="${RUN_SEC_MODEL:-1}"
SEC_MODEL_ID="${SEC_MODEL_ID:-fdtn-ai/Foundation-Sec-8B-Instruct}"
BASE_MODEL="${BASE_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
GRPO_STEPS="${GRPO_STEPS:-60}"
USE_VLLM_GRPO="${USE_VLLM_GRPO:-0}"

START_EPOCH=$(date +%s)
echo "=== GPU Snapshot (amd-smi) ==="
/opt/rocm/core-10.2/bin/amd-smi metric -m || true

echo "=== 1/6: Install python packages ==="
pip3 install --quiet --break-system-packages \
  "pysigma>=0.11" "pysigma-backend-sqlite>=1.0" pyyaml python-evtx peft trl datasets 2>/dev/null \
  || pip3 install --quiet "pysigma>=0.11" "pysigma-backend-sqlite>=1.0" pyyaml python-evtx peft trl datasets

echo "=== 2/6: Fetch real Windows datasets ==="
bash scripts/fetch_datasets.sh

echo "=== 3/6: Build leak-free, zero-OS-shortcut splits ==="
python3 scripts/build_windows_splits.py --data-dir "$REPO_DIR/real_data" --out-dir "$REPO_DIR/data"

echo "=== 4/6: Real SigmaHQ ceiling check via pySigma ==="
python3 scripts/eval_baseline.py --data-dir "$REPO_DIR/data" --sigmahq-dir "$REPO_DIR/real_data/sigmahq" --out "$REPO_DIR/results" --sigmahq-only

run_vllm_eval() {
  local model_id="$1"
  local label="$2"
  local max_len="${3:-4096}"
  echo "--- vLLM Eval: $label ($model_id) ---"
  vllm serve "$model_id" --port 8000 --dtype bfloat16 --max-model-len "$max_len" --gpu-memory-utilization 0.90 > "/tmp/vllm_${label}.log" 2>&1 &
  local pid=$!
  trap "kill $pid 2>/dev/null || true; wait $pid 2>/dev/null || true" RETURN
  for i in $(seq 1 120); do
    if curl -fsS http://localhost:8000/v1/models >/dev/null 2>&1; then
      break
    fi
    sleep 3
  done
  python3 scripts/eval_baseline.py --data-dir "$REPO_DIR/data" --out "$REPO_DIR/results" --model "$model_id" --label "$label"
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  sleep 4
}

if [ "$RUN_BASELINES" = "1" ]; then
  run_vllm_eval "$BASE_MODEL" "base_qwen25_7b" 4096
  if [ "$RUN_SEC_MODEL" = "1" ]; then
    run_vllm_eval "$SEC_MODEL_ID" "base_foundation_sec_8b" 4096 || echo "[warn] Foundation-Sec-8B eval skipped/failed"
  fi
  if [ "$RUN_72B" = "1" ]; then
    run_vllm_eval "Qwen/Qwen2.5-72B-Instruct" "ceiling_qwen25_72b" 4096
  fi
fi

echo "=== 5/6: Clean Windows SFT LoRA baseline ==="
python3 scripts/train_sft_lora.py --model "$BASE_MODEL" --data-dir "$REPO_DIR/data" --sigmahq-dir "$REPO_DIR/real_data/sigmahq" --results-dir "$REPO_DIR/results"

echo "=== 6/6: Native bf16 GRPO / RLVR (Sigma verifiable reward) ==="
VLLM_FLAG=""
if [ "$USE_VLLM_GRPO" = "1" ]; then
  VLLM_FLAG="--use-vllm"
fi
python3 scripts/train_grpo_rlvr.py \
  --model "$BASE_MODEL" \
  --data-dir "$REPO_DIR/data" \
  --results-dir "$REPO_DIR/results" \
  --run-name "grpo_qwen25_7b" \
  --max-steps "$GRPO_STEPS" \
  $VLLM_FLAG

END_EPOCH=$(date +%s)
ELAPSED=$((END_EPOCH - START_EPOCH))
COST=$(python3 -c "print(f'{$ELAPSED * 1.99 / 3600:.2f}')")
echo "=== DONE in ${ELAPSED}s (est. \$${COST} @ \$1.99/hr) ==="
echo "IMPORTANT: Powering off does NOT stop billing. DESTROY the Droplet in the AMD portal after pulling results/!"
