#!/bin/bash
set -euo pipefail
# A2: Reproduce released checkpoint on DUD-E and LIT-PCBA
TASK=DUDE WEIGHT_PATH=savedir_drughash/checkpoint_best.pt bash test.sh
TASK=PCBA WEIGHT_PATH=savedir_drughash/checkpoint_best.pt bash test.sh
# A3: 1-epoch smoke train on 480-sample subset
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True DATA_PATH=train_smoke SAVE_DIR=savedir_smoke TMP_SAVE_DIR=tmp_save_smoke TSB_DIR=tsb_smoke EPOCH=1 bash drughash.sh
