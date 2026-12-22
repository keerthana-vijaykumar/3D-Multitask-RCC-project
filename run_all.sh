#!/usr/bin/env bash
# One command from a fresh clone to the finished report. Safe to run again: finished steps are reused.
set -e
set -o pipefail
cd "$(dirname "$0")"

CONFIG=configs/updated_four_task.yaml
MIN_READY=175

stop() { echo "STOP: $*" >&2; exit 1; }
step() { echo; echo "== $* =="; }

step "Data"
if [ ! -d data ]; then
  [ -f data.zip ] || stop "no data/ folder and no data.zip in $(pwd)"
  # Unzip beside data/ and rename at the end, so an interrupted unzip is never mistaken for complete data.
  rm -rf data.partial
  mkdir data.partial
  python3 -m zipfile -e data.zip data.partial || stop "could not unzip data.zip"
  rm -rf data.partial/__MACOSX
  if [ "$(ls -A data.partial)" = "data" ]; then
    mv data.partial/data data
    rmdir data.partial
  else
    mv data.partial data
  fi
fi
echo "data/ is present"

step "Python packages"
export PIP_BREAK_SYSTEM_PACKAGES=1
# Pin the PyTorch that is already installed, so pip cannot replace the server's CUDA build.
TORCH=$(python3 -c 'import importlib.metadata as m; print(m.version("torch"))' 2>/dev/null) || TORCH=""
CONSTRAINT=$(mktemp)
trap 'rm -f "$CONSTRAINT"' EXIT
if [ -n "$TORCH" ]; then
  echo "Keeping PyTorch $TORCH"
  echo "torch==$TORCH" > "$CONSTRAINT"
fi
python3 -m pip install -r requirements-transfer.txt -c "$CONSTRAINT"

step "GPU test"
python3 - <<'PY' || stop "the GPU test failed; see the message above"
import sys
import torch
if not torch.cuda.is_available():
    sys.exit('PyTorch cannot see a CUDA GPU')
from src.updated_models import FourTaskModel
from src.utils import seed_all
seed_all(2026)
model = FourTaskModel('resnet18', 7).cuda()
with torch.autocast('cuda'):
    outputs = model(torch.randn(2, 2, 96, 96, 96, device='cuda'), torch.randn(2, 7, device='cuda'))
    loss = sum(v.float().square().mean() for v in outputs.values())
torch.amp.GradScaler('cuda').scale(loss).backward()
torch.cuda.synchronize()
print('GPU OK', torch.cuda.get_device_name(0))
PY

step "Inputs"
python3 -m scripts.setup_inputs --config "$CONFIG"

step "UNEST weights"
if [ ! -f pretrained/renal_unest/models/model.pt ]; then
  python3 -m scripts.download_renal_unest
fi
echo "model.pt is present"

step "Prepare patients"
OUT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["output_dir"])' "$CONFIG")
RUN=$OUT/runs/$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_id"])' "$CONFIG")
ready() {
  python3 -c 'import os,sys,pandas as pd; p=sys.argv[1]; print(len(pd.read_csv(p)) if os.path.exists(p) else 0)' "$OUT/dataset_manifest.csv"
}
READY=$(ready)
if [ "$READY" -gt 0 ] && [ "$READY" -lt "$MIN_READY" ] && [ ! -d "$RUN" ]; then
  # An earlier attempt prepared too few patients: retry the failed ones. Never done once training has started.
  python3 -m scripts.prepare_updated --config "$CONFIG" --refresh
else
  python3 -m scripts.prepare_updated --config "$CONFIG"
fi
READY=$(ready)
echo "Patients ready: $READY"
[ "$READY" -ge "$MIN_READY" ] || stop "only $READY patients are ready, need at least $MIN_READY; reasons are in $OUT/skipped_cases.csv"

step "Training"
if [ -d "$RUN" ]; then
  python3 -m scripts.train_updated --config "$CONFIG" --resume
else
  python3 -m scripts.train_updated --config "$CONFIG"
fi

echo
echo "ALL DONE"
