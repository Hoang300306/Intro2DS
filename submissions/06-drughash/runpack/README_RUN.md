# Run Package — DrugHash (`06-drughash`) — A3 Smoke + 300-Update Timing

## 1. One Command to Start

From the directory containing this `runpack/` folder (or inside `submissions/06-drughash/runpack/`):

```bash
python run_package.py --gpu 0 --work-dir ./work_06_drughash
```

- Replace `--gpu 0` with the integer index of the assigned quiet $\ge 24\text{ GB}$ GPU.
- Optional flags:
  - `--repo-root ../..` (path to the `Intro2DS` checkout containing `tools/apply_variant.py`, `splits/`, and `submissions/06-drughash/`).
  - `--data-archive /path/to/data_and_train.tar.gz` (optional pre-downloaded DrugCLIP/DrugHash `train_no_test_af/` + pretrained weights `mol_pre_no_h_220816.pt` and `pocket_pre_220816.pt` if already cached on the machine; if omitted, the script checks `<work-dir>/DrugHash` and tells you which file is missing).
  - `--skip-lockfile-abort` (only if the operator intentionally runs on a system Python/CUDA image whose base packages differ from Colab's `cu130` image; by default Rule 3 compares critical package versions and `pip freeze` and aborts on mismatch).

---

## 2. Requirements

| Resource | Requirement |
|---|---|
| **GPU** | **1 $\times$ NVIDIA GPU with $\ge 24\text{ GB}$ VRAM** (pinned via `--gpu <idx>`, keeping `batch_size=48, update_freq=1, recycling=3` unmodified). Must run **uncontended (quiet box)** during the `step5_300_update_timing` step. |
| **System RAM** | $\ge 16\text{ GB}$ host RAM (`--num-workers 2`). |
| **Disk Space** | $\ge 15\text{ GB}$ free in `--work-dir` (`train_no_test_af/train.lmdb` is ~6.4 GB, `valid.lmdb` is ~30 MB, pretrained weights ~360 MB, checkpoints ~1.1 GB). |
| **Network / Hosts Reached** | `github.com` (clones `nwod-edispu/DrugHash` at `b6074ea444ff3208a280dc854418e0e9478dafdd` and `dptech-corp/Uni-Core` at `ace6fae1c8479a9751f2bb1e1d6e4047427bc134`), `pypi.org` / `files.pythonhosted.org` (if building packages). |

---

## 3. Execution Steps & Every Stop Point

Every expensive step writes an idempotent marker under `<work-dir>/out/markers/<step>.done` and records its wall-clock time, GPU index, and `nvidia-smi` snapshot to `<work-dir>/out/timings.json`. If re-run, completed steps with existing markers are skipped in seconds.

1. **`step0_preflight_and_gpu_pin` (Rule 2, Rule 6)**:
   - Pins `CUDA_VISIBLE_DEVICES=<gpu>` before importing `torch`.
   - **Stops if**: `nvidia-smi` fails, `CUDA (?:UMD )?Version:` cannot be parsed (prints full `nvidia-smi` output), `torch.cuda.device_count() != 1`, or total GPU VRAM $< 22\text{ GiB}$.
   - Reads `prev_out/` (`submissions/06-drughash/A1_env/summary.json` and `A2_reproduce/summary.json`) and logs the prior A1/A2 state before doing anything.

2. **`step1_env_and_unicore_build` (Rule 3 & Reviewer Point 2)**:
   - Verifies the environment against `submissions/06-drughash/A1_env/requirements.txt` (`pip freeze` diff written to `out/pip_freeze_diff.txt`; aborts on core package mismatch unless `--allow-env-diff` is passed on a different CUDA driver host).
   - Clones `https://github.com/dptech-corp/Uni-Core.git`, checks out pinned commit **`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`**, asserts `git rev-parse HEAD == ace6fae1c8479a9751f2bb1e1d6e4047427bc134`, and builds with **`--enable-cuda-ext`** (`DISABLE_CUDA_EXT=0 pip install --no-build-isolation -v --config-settings="--global-option=--enable-cuda-ext" .`).
   - Verifies whether each fused CUDA kernel (`unicore_fused_multi_tensor`, `unicore_fused_rounding`, `unicore_fused_layer_norm`, `unicore_fused_softmax_dropout`) actually loaded in Python and writes the complete build manifest (commit, compiler flags, nvcc version, loaded extension booleans, and import output) to **`out/unicore_build.json`**. This exact `Uni-Core` build is locked for A3, B, and both C arms.
   - **Stops if**: `Uni-Core` commit does not match `ace6fae1c8479a9751f2bb1e1d6e4047427bc134` or build fails.

3. **`step2_clone_and_patch_drughash` (Rule 1, Contract Rule 4)**:
   - Clones `https://github.com/nwod-edispu/DrugHash.git` at `b6074ea444ff3208a280dc854418e0e9478dafdd`, applies `submissions/06-drughash/code/changes.diff`, and verifies `sha256sum -c submissions/06-drughash/code/frozen.sha256`.
   - **Stops if**: `git rev-parse HEAD` mismatches, `git apply` fails, or any file in `frozen.sha256` fails verification.

4. **`step3_check_source_data` (Rule 4, Contract Rule 7)**:
   - Checks that `train_no_test_af/train.lmdb`, `train_no_test_af/valid.lmdb`, `train_no_test_af/dict_mol.txt`, `train_no_test_af/dict_pkt.txt`, `mol_pre_no_h_220816.pt`, and `pocket_pre_220816.pt` are present.
   - Runs `python tools/apply_variant.py --check-source splits/specs/drugclip_train_ligandish/drugclip_train_ligandish.json.gz train_no_test_af/train.lmdb`.
   - **Stops if**: `--check-source` fails (`66,164` records, digest `a6241dbbed25dacdc8952b4aa4d2b221f996420f4a218a1d29b90b50a0c09d08`) or any pretrained weight file is missing.

5. **`step4_a3_smoke_train` (A3 Real Training Verification)**:
   - Builds the 480-record (`10` batches at `batch_size=48, update_freq=1`) smoke subset `train_smoke/train.lmdb` via `make_smoke_subset.py` and runs 1 epoch (`EPOCH=1`) of `drughash.sh` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Verifies that:
     1. Zero `CUDA out of memory` warnings occur (`oom_count == 0`),
     2. Training loss is finite on all 10 updates,
     3. Validation pass on `valid.lmdb` (`263` records) completes and logs `valid_bedroc`,
     4. `checkpoint_best.pt` and `checkpoint_last.pt` exist and reload cleanly via `checkpoint_utils.load_checkpoint_to_cpu`.
   - Writes `out/A3_smoke/log.txt` and `out/A3_smoke/summary.json`.
   - **Stops if**: Non-zero exit code, any OOM occurs, loss is NaN/Inf, or checkpoint reload fails.

6. **`step5_300_update_timing` (Dedicated 300-Update `s/step` Measurement — Uncontended Box)**:
   - **Separate step with its own independent timer (`out/timings.json`)**, NOT folded into the smoke run.
   - Runs `unicore-train` on the full `train_no_test_af` dataset (`66,164` records, `batch_size=48`, `update_freq=1`, `seed=1`, `--log-interval 10`, `--max-update 300`, `--no-epoch-checkpoints`) for exactly **300 updates**.
   - Parses per-interval `train_wall` and `ups` (updates/sec) across updates `50..300` (after CUDA warmup) and overall wall clock for all 300 updates.
   - Writes `out/timing_300_updates.log` and `out/b_c_cost_estimate.json` containing:
     - Measured steady-state **`s_per_step`** and overall **`s_per_step_including_warmup`**,
     - Exact GPU-hour arithmetic for **Checkpoint B** (`1,379` steps/epoch $\times 200$ epochs = `275,800` steps + `200` validation passes + `1.04` h evaluation),
     - Exact GPU-hour arithmetic for **Checkpoint C** (`1,227` steps/epoch $\times 200$ epochs = `245,400` steps $\times 2$ variants + validation + evaluation).
   - **Stops if**: Process exits non-zero, OOM occurs, fewer than 300 updates complete, or `s/step` parse fails.

