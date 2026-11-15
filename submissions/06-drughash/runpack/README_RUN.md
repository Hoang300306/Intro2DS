# Run Package — DrugHash (`06-drughash`) — A3 Smoke + 300-Update Timing

## 1. One Command to Start

From `submissions/06-drughash/runpack/` (or from the root of a standalone extracted runpack archive):

```bash
python run_package.py --gpu 0 --work-dir ./work_06_drughash
```

- Replace `--gpu 0` with the integer index of the assigned quiet $\ge 24\text{ GB}$ GPU.
- Optional flags:
  - `--repo-root ../..` (path to the `Intro2DS` checkout containing `tools/apply_variant.py`, `splits/`, and `submissions/06-drughash/`; automatically resolved when running inside `submissions/06-drughash/runpack/` or from a standalone bundle).
  - `--data-archive /path/to/data_or_archive` (optional `.zip`/`.tar`/`.tar.gz` archive OR existing directory containing DrugCLIP/DrugHash `train_no_test_af/` / `train_no_test_af.zip` + pretrained weights `mol_pre_no_h_220816.pt` and `pocket_pre_220816.pt`; if a directory is passed, `step3` links individual files or extracts `train_no_test_af.*` into `<work-dir>/DrugHash`; if omitted, the script checks `<work-dir>/DrugHash`).
  - `--allow-env-diff` (do not abort if the shared server's preinstalled core package versions differ from Colab's `cu130` `A1_env/requirements.txt`; missing required packages are still auto-installed from `A1_env/requirements.txt` before checking).
  - `--rebuild-unicore` (force a clean rebuild of `Uni-Core` with `--enable-cuda-ext`).
  - `--allow-unicore-fallback` (dry-run only: allow building `Uni-Core` without `--enable-cuda-ext` on `<24 GB` test machines if system `nvcc` mismatches `torch.version.cuda`; do **not** pass on the $\ge 24\text{ GB}$ production box).
  - `--batch-size-override <int>` (dry-run only: override `batch_size=48` and `batch_size_valid=48` in an untracked temporary copy of `drughash.sh` for `<24 GB` end-to-end tests such as `--batch-size-override 16` on Colab T4; omitted by default on $\ge 24\text{ GB}$ GPUs so upstream `batch_size=48` stays untouched).
  - `--timing-updates 300` (number of updates to run in Step 5; can be lowered to `20` when dry-running the package on a subset).
  - `--min-vram-gib 22.0` (minimum GPU VRAM check in Step 0; default `22.0` GiB for a $\ge 24\text{ GB}$ GPU).

---

## 2. Requirements

| Resource | Requirement |
|---|---|
| **GPU** | **1 $\times$ NVIDIA GPU with $\ge 24\text{ GB}$ VRAM** (pinned via `--gpu <idx>`, keeping upstream `batch_size=48, update_freq=1, max_pocket_atoms=256` and effective `recycling=1` unmodified). Must run **uncontended (quiet GPU)** during `step5_300_update_timing`. |
| **System RAM** | $\ge 16\text{ GB}$ host RAM (`--num-workers 2`). |
| **Disk Space** | $\ge 15\text{ GB}$ free in `--work-dir` (`train_no_test_af/train.lmdb` is ~6.4 GB, `valid.lmdb` is ~30 MB, pretrained weights ~360 MB, checkpoints ~1.1 GB). |
| **Network / Hosts Reached** | `github.com` (clones `nwod-edispu/DrugHash` at `b6074ea444ff3208a280dc854418e0e9478dafdd` and `dptech-corp/Uni-Core` at `ace6fae1c8479a9751f2bb1e1d6e4047427bc134`). |

---

## 3. Execution Steps & Every Stop Point

Steps 1–5 write idempotent completion markers under `<work-dir>/out/markers/<step>.done` and record wall-clock time, GPU index, and `nvidia-smi -i <gpu>` snapshots to `<work-dir>/out/timings.json`. **`step0_preflight_and_gpu_pin` runs unconditionally on every invocation** so GPU pinning and VRAM are always verified even on a resumed run.

1. **`step0_preflight_and_gpu_pin` (Rule 2, Rule 6 — Always Runs)**:
   - Pins `CUDA_VISIBLE_DEVICES=<gpu>` before importing `torch` and queries `nvidia-smi -i <gpu>`.
   - Reads `submissions/06-drughash/A1_env/summary.json` and `A2_reproduce/summary.json` and logs the prior A1/A2 state (`changes_diff_sha256` and `frozen_sha256_file`).
   - **Stops if**: `nvidia-smi -i <gpu>` fails, `CUDA (?:UMD )?Version:` cannot be parsed (prints full `nvidia-smi` output), `torch.cuda.device_count() != 1`, or total GPU VRAM $< 22.0\text{ GiB}$.

2. **`step1_env_and_unicore_build` (Rule 3 & Reviewer Point 2)**:
   - Installs any missing required dependencies (`lmdb`, `rdkit`, `scikit-learn`, `scipy`, `numpy`, `pandas`, `tqdm`, `tensorboard`, `ml-collections`, `tensorboardx`, `wheel`, `ninja`) pinned to `A1_env/requirements.txt`, then runs `pip list --format=freeze` (matching how `A1_env/requirements.txt` was generated), compares core packages (`torch`, `numpy`, `scipy`, `scikit-learn`, `rdkit`, `lmdb`), writes `out/pip_freeze_diff.json`, and aborts on mismatch unless `--allow-env-diff` is passed.
   - Records `nvcc --version`, clones `https://github.com/dptech-corp/Uni-Core.git`, checks out pinned commit **`ace6fae1c8479a9751f2bb1e1d6e4047427bc134`**, asserts `git rev-parse HEAD == ace6fae1c8479a9751f2bb1e1d6e4047427bc134`, and builds with `--enable-cuda-ext` (`DISABLE_CUDA_EXT=0`, via `python setup.py bdist_wheel --enable-cuda-ext` + `pip install`, falling back to `python setup.py install --enable-cuda-ext`).
   - Imports `unicore.optim.fused_adam`, `unicore.modules.layer_norm`, `unicore.modules.rms_norm`, and `unicore.modules.softmax_dropout` and checks whether any `<kernel> is not installed corrected` message is emitted for `fused_multi_tensor`, `fused_rounding`, `fused_layer_norm`, `fused_rms_norm`, and `fused_softmax`. Writes the full build manifest to **`out/unicore_build.json`**.
   - **Stops if**: Package install fails, core packages remain mismatched (without `--allow-env-diff`), `Uni-Core` SHA mismatches, or `--enable-cuda-ext` build fails (unless `--allow-unicore-fallback` is set for dry-run testing).

3. **`step2_clone_and_patch_drughash` (Rule 1, Contract Rule 4)**:
   - Clones `https://github.com/nwod-edispu/DrugHash.git` at `b6074ea444ff3208a280dc854418e0e9478dafdd`, applies `submissions/06-drughash/code/changes.diff`, and verifies all 50 file SHA-256 digests in `submissions/06-drughash/code/frozen.sha256`.
   - **Stops if**: `git rev-parse HEAD` mismatches, `git apply` fails, or any file in `frozen.sha256` fails verification.

4. **`step3_check_source_data` (Rule 4, Contract Rule 7)**:
   - If `--data-archive` points to an existing directory, symlinks (or copies) individual missing files (`train_no_test_af/train.lmdb`, `train_no_test_af/valid.lmdb`, `mol_pre_no_h_220816.pt`, `pocket_pre_220816.pt`), or extracts `train_no_test_af.zip`/`.tar.gz`/`.tgz`/`.tar` if present, into `<work-dir>/DrugHash/`. If `--data-archive` points to a `.zip`/`.tar*` file, extracts it into `<work-dir>/DrugHash/`.
   - Automatically downloads `mol_pre_no_h_220816.pt` and `pocket_pre_220816.pt` from the official Uni-Mol release (Hugging Face / GitHub release) if still missing locally.
   - Verifies that `train_no_test_af/train.lmdb`, `train_no_test_af/valid.lmdb`, `train_no_test_af/dict_mol.txt`, `train_no_test_af/dict_pkt.txt`, `mol_pre_no_h_220816.pt`, and `pocket_pre_220816.pt` exist.
   - Runs `python tools/apply_variant.py --check-source splits/specs/drugclip_train_ligandish/drugclip_train_ligandish.json.gz train_no_test_af/train.lmdb`.
   - **Stops if**: `--data-archive` path does not exist, pretrained download fails, `--check-source` fails (`66,164` records, digest `a6241dbbed25dacdc8952b4aa4d2b221f996420f4a218a1d29b90b50a0c09d08`), or any required file is missing.

5. **`step4_a3_smoke_train` (A3 Real Training Verification)**:
   - Builds the 480-record (`10` batches at `batch_size=48, update_freq=1`) smoke subset `train_smoke/train.lmdb` via `make_smoke_subset.py` and runs 1 epoch (`EPOCH=1`) of `bash drughash.sh` with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   - Verifies that:
     1. Zero `CUDA out of memory` warnings occur (`oom_count == 0`),
     2. At least `10` optimizer updates complete (`num_updates >= 10`),
     3. All logged training and validation `loss` values are finite (not `NaN` or `Inf`),
     4. `checkpoint_best.pt` and `checkpoint_last.pt` exist and reload cleanly via `checkpoint_utils.load_checkpoint_to_cpu`.
   - Writes `out/A3_smoke/log.txt` and `out/A3_smoke/summary.json`.
   - **Stops if**: Non-zero exit code, any OOM occurs, `num_updates < 10`, loss is non-finite, or checkpoint reload fails.

6. **`step5_300_update_timing` (Dedicated 300-Update `s/step` Measurement — Quiet GPU)**:
   - **Separate step with its own independent timer (`out/timings.json`)**, NOT folded into the smoke run.
   - First runs `assert_gpu_quiet(<gpu>)` (`nvidia-smi -i <gpu> --query-compute-apps=pid,process_name,used_memory`) and aborts if any other compute process is using the GPU.
   - Runs **`bash drughash.sh`** directly on `train_no_test_af` (`66,164` records, `batch_size=48`, `update_freq=1`, `seed=1`) so all flags match Checkpoint B verbatim, streaming stdout and stopping cleanly as soon as `num_updates >= 300` is reached.
   - Computes steady-state `s/step` using the **difference** in elapsed wall-clock time between the post-warmup interval (`num_updates = 100`) and `num_updates = 300` (`(t_300 - t_100) / (300 - 100)`), avoiding any summation of cumulative `wall` / `train_wall` counters.
   - Writes `out/timing_300_updates.log` and `out/b_c_cost_estimate.json` with exact projected GPU-hours for Checkpoint B (`275,800` steps) and Checkpoint C (`245,400` steps $\times 2$ variants).
   - **Stops if**: GPU is contended, OOM occurs, fewer than 300 updates complete, or log parsing fails.
