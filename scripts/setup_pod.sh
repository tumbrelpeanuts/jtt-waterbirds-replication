#!/usr/bin/env bash
# Setup for JTT on a RunPod PyTorch pod. Run from /workspace:
#   git clone https://github.com/tumbrelpeanuts/jtt-waterbirds-replication.git
#   bash jtt-waterbirds-replication/scripts/setup_pod.sh
# Safe to re-run after every pod restart (packages outside /workspace are wiped on Stop).
set -euo pipefail
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
JTT_COMMIT=1de6cc5b65e56e8d4db9ad6beb27c3070ba3ee1b   # anniesch/jtt master, 2022-07-15
cd /workspace

# 1. Code: the original JTT repo at a pinned commit, plus this repo's scripts
[ -d jtt ] || git clone https://github.com/anniesch/jtt.git
cd jtt
if [ "$(git rev-parse HEAD)" != "$JTT_COMMIT" ]; then
  git checkout -q "$JTT_COMMIT"
fi
for f in patch_jtt.py check_results.py smoke_test.sh get_waterbirds_hf.py run_all.py summarize.py; do
  cp "$SCRIPTS/$f" .
done

# 2. Python packages. Do NOT run "pip install -r requirements.txt":
#    it pins torch 1.6, which can't run on this GPU. Keep the pod's PyTorch.
#    transformers + scikit-learn: imported at the top of the data loaders even for Waterbirds.
#    datasets: used by get_waterbirds_hf.py to download the data.
pip install -q pytorch-transformers transformers scikit-learn wandb scipy pandas matplotlib tqdm datasets
apt-get update -qq && apt-get install -y -qq tmux > /dev/null

# 3. Compatibility fixes
python patch_jtt.py

# 4. Waterbirds data (~490 MB). The README's link (nlp.stanford.edu) and the WILDS copy on
#    CodaLab were unreachable or timed out from RunPod, so this uses the Hugging Face mirror
#    (salman53/waterbirds), converted to the layout the repo expects. The sanity check below
#    verifies the split sizes and training group counts match the original dataset.
DATA=cub/data/waterbird_complete95_forest2water2
if [ ! -f "$DATA/metadata.csv" ]; then
  rm -rf "$DATA"
  python get_waterbirds_hf.py
fi

# 5. Sanity checks
python - <<'PY'
import os, torch, pandas as pd
print("CUDA available:", torch.cuda.is_available(), "|", torch.cuda.get_device_name(0))
print("torch", torch.__version__)
import pytorch_transformers, transformers, sklearn  # imported by the repo at startup
root = "cub/data/waterbird_complete95_forest2water2"
df = pd.read_csv(f"{root}/metadata.csv")
print("Images per split (0=train,1=val,2=test):", df.split.value_counts().sort_index().to_dict())
tr = df[df.split == 0]
print("Train groups (y,place):", tr.groupby(["y", "place"]).size().to_dict())
missing = sum(not os.path.exists(os.path.join(root, f)) for f in df.img_filename)
print("Missing image files:", missing)
PY
echo
echo "JTT code at commit: $(git rev-parse HEAD)"
echo "Setup OK if: 4795 / 1199 / 5794 images, train groups 3498 / 184 / 56 / 1057, 0 missing images."
echo "Next (optional end-to-end check):  cd /workspace/jtt && tmux new -s smoke   then   bash smoke_test.sh"
echo "Full experiment:                   cd /workspace/jtt && tmux new -s main    then   python run_all.py"
