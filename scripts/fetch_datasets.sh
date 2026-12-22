#!/usr/bin/env bash
# Fetch REAL public Windows cybersecurity datasets on the Linux MI300X VM ONLY.
# Never run on Windows — AV/Defender may quarantine real .evtx attack captures.
set -euo pipefail

DATA_DIR="${DATA_DIR:-$HOME/sigma-rlvr-rocm/real_data}"
mkdir -p "$DATA_DIR"

echo "=== 1/5: Verify Python deps ==="
python3 -c "import yaml, Evtx, sigma" 2>/dev/null || {
  apt-get -qq update
  apt-get -qq install -y python3-yaml python3-pip unzip curl git >/dev/null || true
  pip3 install --quiet --break-system-packages \
    "pysigma>=0.11" "pysigma-backend-sqlite>=1.0" pyyaml python-evtx 2>/dev/null \
    || pip3 install --quiet "pysigma>=0.11" "pysigma-backend-sqlite>=1.0" pyyaml python-evtx
}

echo "=== 2/5: OTRF/Security-Datasets (real recorded Windows attack JSON) ==="
if [ ! -d "$DATA_DIR/otrf" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/OTRF/Security-Datasets.git "$DATA_DIR/otrf"
  git -C "$DATA_DIR/otrf" sparse-checkout set \
    datasets/atomic/windows/credential_access \
    datasets/atomic/windows/execution \
    datasets/atomic/windows/lateral_movement \
    datasets/atomic/windows/persistence \
    datasets/atomic/windows/discovery \
    datasets/atomic/windows/defense_evasion
fi
echo "OTRF zip count: $(find "$DATA_DIR/otrf" -name '*.zip' | wc -l)"

echo "=== 3/5: NextronSystems/evtx-baseline v0.8.5 (real benign Win10 & Win2022 EVTX) ==="
mkdir -p "$DATA_DIR/evtx_baseline/win10_client" "$DATA_DIR/evtx_baseline/win2022_ad" "$DATA_DIR/evtx_baseline/win2022_srv"
for pair in \
  "win10-client.tgz:$DATA_DIR/evtx_baseline/win10_client" \
  "win2022-ad.tgz:$DATA_DIR/evtx_baseline/win2022_ad" \
  "win2022-evtx.tgz:$DATA_DIR/evtx_baseline/win2022_srv"; do
  name="${pair%%:*}"
  dest="${pair#*:}"
  if [ -z "$(find "$dest" -name '*.evtx' | head -n 1)" ]; then
    echo "Downloading $name..."
    curl -fsSL "https://github.com/NextronSystems/evtx-baseline/releases/download/v0.8.5/$name" -o "/tmp/$name"
    tar -xzf "/tmp/$name" -C "$dest"
    rm -f "/tmp/$name"
  fi
done
echo "evtx-baseline EVTX count: $(find "$DATA_DIR/evtx_baseline" -name '*.evtx' | wc -l)"

echo "=== 4/5: sbousseaden/EVTX-ATTACK-SAMPLES (held-out cross-dataset OOD EVTX) ==="
if [ ! -d "$DATA_DIR/evtx_samples" ]; then
  git clone --depth 1 https://github.com/sbousseaden/EVTX-ATTACK-SAMPLES.git "$DATA_DIR/evtx_samples"
fi
echo "EVTX-ATTACK-SAMPLES count: $(find "$DATA_DIR/evtx_samples" -name '*.evtx' | wc -l)"

echo "=== 5/5: SigmaHQ/sigma (real community Windows rules) ==="
if [ ! -d "$DATA_DIR/sigmahq" ]; then
  git clone --depth 1 --filter=blob:none --sparse https://github.com/SigmaHQ/sigma.git "$DATA_DIR/sigmahq"
  git -C "$DATA_DIR/sigmahq" sparse-checkout set \
    rules/windows/process_creation \
    rules/windows/process_access \
    rules/windows/network_connection \
    rules/windows/registry \
    rules/windows/powershell \
    rules/windows/image_load \
    rules/windows/file
fi
echo "SigmaHQ yml count: $(find "$DATA_DIR/sigmahq" -name '*.yml' | wc -l)"

echo "=== ALL REAL WINDOWS DATASETS READY ($DATA_DIR) ==="
du -sh "$DATA_DIR"/*
