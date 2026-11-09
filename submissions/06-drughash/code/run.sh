#!/bin/bash
# Every command run for 06-drughash Checkpoint A, in order, verbatim.
set -euo pipefail

# ---- A1: environment & frozen evaluation path ------------------------------------------------
cd /content
git clone https://github.com/nwod-edispu/DrugHash.git /content/DrugHash
cd /content/DrugHash
git checkout b6074ea444ff3208a280dc854418e0e9478dafdd
git reset --hard b6074ea444ff3208a280dc854418e0e9478dafdd

git apply /content/Intro2DS/submissions/06-drughash/code/changes.diff
sha256sum -c --quiet /content/Intro2DS/submissions/06-drughash/code/frozen.sha256

pip install -q lmdb rdkit scikit-learn gdown
git clone https://github.com/dptech-corp/Uni-Core.git /content/Uni-Core
cd /content/Uni-Core
git rev-parse HEAD
pip install --no-build-isolation .

A1_DIR="/content/Intro2DS/submissions/06-drughash/A1_env"
mkdir -p "$A1_DIR"
nvidia-smi > "$A1_DIR/nvidia-smi.txt"
pip list --format=freeze > "$A1_DIR/requirements.txt"

cd /content/DrugHash
PYTHONPATH=/content/DrugHash python -c "import unicore, unimol, torch; print('torch:', torch.__version__); print('cuda:', torch.version.cuda); print('available:', torch.cuda.is_available())" > "$A1_DIR/import_test.txt" 2>&1

# Verify released training data digest
python /content/Intro2DS/tools/apply_variant.py --check-source \
    /content/Intro2DS/splits/specs/drugclip_train_ligandish/drugclip_train_ligandish.json.gz \
    /content/DrugHash/train_no_test_af/train.lmdb

# ---- A2: score the released checkpoint on DUD-E and LIT-PCBA ---------------------------------
cd /content/DrugHash
A2_DIR="/content/Intro2DS/submissions/06-drughash/A2_reproduce"
mkdir -p "$A2_DIR"
find ./data/DUD-E/raw/all/ -maxdepth 1 -type f -delete || true
find ./data/lib-pcba/raw/lit_pcba/ -maxdepth 1 -type f -delete || true

rm -f "$A2_DIR/log.txt"
echo "=== START DUDE ===" | tee -a "$A2_DIR/log.txt"
TASK=DUDE WEIGHT_PATH="savedir_drughash/checkpoint_best.pt" bash test.sh 2>&1 | tee -a "$A2_DIR/log.txt"
echo "=== END DUDE (exit=0) ===" | tee -a "$A2_DIR/log.txt"

echo "=== START PCBA ===" | tee -a "$A2_DIR/log.txt"
TASK=PCBA WEIGHT_PATH="savedir_drughash/checkpoint_best.pt" bash test.sh 2>&1 | tee -a "$A2_DIR/log.txt"
echo "=== END PCBA (exit=0) ===" | tee -a "$A2_DIR/log.txt"

python /content/Intro2DS/submissions/06-drughash/code/make_per_target.py DUDE "$A2_DIR/log.txt" "$A2_DIR/per_target_DUDE.csv"
python /content/Intro2DS/submissions/06-drughash/code/make_per_target.py PCBA "$A2_DIR/log.txt" "$A2_DIR/per_target_PCBA.csv"

# Count pockets per target in DUD-E and LIT-PCBA & compare pocket_bsz=4 vs pocket_bsz=64 hashes
python3 /content/run_step2_3.py 2>&1 | tee "$A2_DIR/log_pocket_hash_bsz4_vs_bsz64.txt"

# ---- A3: 1-epoch smoke train on 480-record subset (without and with expandable_segments) -----
cd /content/DrugHash
A3_DIR="/content/Intro2DS/submissions/06-drughash/A3_smoke"
mkdir -p "$A3_DIR"
python /content/Intro2DS/submissions/06-drughash/code/make_smoke_subset.py train_no_test_af train_smoke 480

# Run 1: default PyTorch CUDA allocator (without expandable_segments)
rm -rf savedir_smoke tmp_save_smoke tsb_smoke "$A3_DIR/log.txt"
echo "=== START SMOKE TRAIN: $(date -Iseconds) ===" | tee -a "$A3_DIR/log.txt"
DATA_PATH="train_smoke" SAVE_DIR="savedir_smoke" TMP_SAVE_DIR="tmp_save_smoke" TSB_DIR="tsb_smoke" EPOCH=1 bash drughash.sh 2>&1 | tee -a "$A3_DIR/log.txt"
echo "=== END SMOKE TRAIN: $(date -Iseconds) ===" | tee -a "$A3_DIR/log.txt"
PYTHONPATH=/content/DrugHash python -c "from unicore import checkpoint_utils; s = checkpoint_utils.load_checkpoint_to_cpu('savedir_smoke/checkpoint_best.pt'); print('Reloaded keys:', list(s.keys()))" | tee -a "$A3_DIR/log.txt"

# Run 2: with PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -rf savedir_smoke_exp tmp_smoke_exp tsb_smoke_exp
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DATA_PATH="train_smoke" SAVE_DIR="savedir_smoke_exp" TMP_SAVE_DIR="tmp_smoke_exp" TSB_DIR="tsb_smoke_exp" EPOCH=1 bash drughash.sh 2>&1 | tee "$A3_DIR/log_expandable_segments.txt"
