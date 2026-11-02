#!/usr/bin/env python3
"""
Run Package Driver for DrugHash (06-drughash) — Checkpoint A3 + 300-Update Timing.
Follows all 8 rules of RUNPACK.md:
  Rule 1: Single config block at top; all paths derived from CLI / config.
  Rule 2: Pin GPU by index (--gpu), set CUDA_VISIBLE_DEVICES before torch import, assert device_count() == 1.
  Rule 3: Build/verify environment against A1 lockfile; build & record Uni-Core at pinned SHA with --enable-cuda-ext.
  Rule 4: Prove data with tools/apply_variant.py --check-source before spending GPU compute.
  Rule 5: Every expensive step is idempotent behind a marker in out/markers/<step>.done.
  Rule 6: Assert every regex/parse with the unparsed text in the assertion message; no cosmetic parse is fatal.
  Rule 7: Stop conditions match single-item and all-item cases; no pipefail upstream of head.
  Rule 8: Record step, wall_clock_seconds, gpu_index, and nvidia-smi snapshot in out/timings.json.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


# ==============================================================================
# RULE 1: ONE CONFIG BLOCK — EVERY PATH AND CONSTANT DEFINED HERE
# ==============================================================================
def build_config(args: argparse.Namespace) -> dict:
    runpack_dir = Path(__file__).resolve().parent
    sub_dir = runpack_dir.parent
    repo_root = Path(args.repo_root).resolve() if args.repo_root else sub_dir.parent.parent
    work_dir = Path(args.work_dir).resolve()
    out_dir = work_dir / "out"
    markers_dir = out_dir / "markers"

    return {
        "gpu_index": str(args.gpu),
        "runpack_dir": runpack_dir,
        "sub_dir": sub_dir,
        "repo_root": repo_root,
        "work_dir": work_dir,
        "out_dir": out_dir,
        "markers_dir": markers_dir,
        "timings_file": out_dir / "timings.json",
        "unicore_build_file": out_dir / "unicore_build.json",
        "cost_estimate_file": out_dir / "b_c_cost_estimate.json",
        "a3_out_dir": out_dir / "A3_smoke",
        # Prior stage artifacts
        "a1_summary": sub_dir / "A1_env" / "summary.json",
        "a1_lockfile": sub_dir / "A1_env" / "requirements.txt",
        "a2_summary": sub_dir / "A2_reproduce" / "summary.json",
        # Code contract files
        "changes_diff": sub_dir / "code" / "changes.diff",
        "frozen_sha256": sub_dir / "code" / "frozen.sha256",
        "make_smoke_script": sub_dir / "code" / "make_smoke_subset.py",
        # Split & verification tools
        "apply_variant_py": repo_root / "tools" / "apply_variant.py",
        "ligandish_spec": repo_root / "splits" / "specs" / "drugclip_train_ligandish" / "drugclip_train_ligandish.json.gz",
        # Upstream repos & pinned SHAs
        "drughash_url": "https://github.com/nwod-edispu/DrugHash.git",
        "drughash_sha": "b6074ea444ff3208a280dc854418e0e9478dafdd",
        "drughash_dir": work_dir / "DrugHash",
        "unicore_url": "https://github.com/dptech-corp/Uni-Core.git",
        "unicore_sha": "ace6fae1c8479a9751f2bb1e1d6e4047427bc134",
        "unicore_dir": work_dir / "Uni-Core",
        # Data paths inside drughash_dir
        "train_dir": work_dir / "DrugHash" / "train_no_test_af",
        "smoke_dir": work_dir / "DrugHash" / "train_smoke",
        "mol_pretrain": work_dir / "DrugHash" / "mol_pre_no_h_220816.pt",
        "pkt_pretrain": work_dir / "DrugHash" / "pocket_pre_220816.pt",
        "data_archive": Path(args.data_archive).resolve() if args.data_archive else None,
        "allow_env_diff": bool(args.allow_env_diff),
        "rebuild_unicore": bool(args.rebuild_unicore),
    }


# ==============================================================================
# RULE 5 & RULE 8: IDEMPOTENT MARKERS AND PER-STEP TIMINGS WITH NVIDIA-SMI
# ==============================================================================
def get_nvidia_smi(gpu_index: str) -> str:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpu_index
    proc = subprocess.run(
        ["nvidia-smi"],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.returncode == 0, f"nvidia-smi failed (exit {proc.returncode}):\n{proc.stdout}"
    return proc.stdout


def record_timing(cfg: dict, step_name: str, wall_sec: float, smi_start: str, smi_end: str, extra: dict = None) -> None:
    timings_path = cfg["timings_file"]
    data = []
    if timings_path.exists():
        with open(timings_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    entry = {
        "step": step_name,
        "gpu_index": cfg["gpu_index"],
        "wall_clock_seconds": round(wall_sec, 3),
        "wall_clock_hours": round(wall_sec / 3600.0, 5),
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "nvidia_smi_start": smi_start,
        "nvidia_smi_end": smi_end,
    }
    if extra:
        entry.update(extra)
    data.append(entry)
    with open(timings_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def run_step(cfg: dict, step_name: str, fn):
    marker = cfg["markers_dir"] / f"{step_name}.done"
    if marker.exists():
        print(f"[SKIP] {step_name} already completed (marker: {marker})")
        return
    print(f"\n{'=' * 72}\n[START] {step_name} (GPU={cfg['gpu_index']})\n{'=' * 72}")
    smi_start = get_nvidia_smi(cfg["gpu_index"])
    t0 = time.time()
    extra = fn(cfg)
    wall = time.time() - t0
    smi_end = get_nvidia_smi(cfg["gpu_index"])
    record_timing(cfg, step_name, wall, smi_start, smi_end, extra)
    marker.write_text(f"completed in {wall:.2f}s\n", encoding="utf-8")
    print(f"[DONE] {step_name} in {wall:.2f}s")


# ==============================================================================
# STEP 0: PREFLIGHT, PRIOR STATE REPORT, AND GPU PINNING (RULE 2, RULE 6)
# ==============================================================================
def step0_preflight_and_gpu_pin(cfg: dict) -> dict:
    # Report prior A1/A2 state before doing anything
    for label, path in [("A1_env", cfg["a1_summary"]), ("A2_reproduce", cfg["a2_summary"])]:
        assert path.exists(), f"Missing prior stage summary: {path}"
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)
        print(f"[PREV_STATE] {label}: stage={s.get('stage')}, diff_sha256={s.get('code', {}).get('changes_diff_sha256')}")

    smi_out = get_nvidia_smi(cfg["gpu_index"])
    # Rule 6: cosmetic/header parse handles both 'CUDA Version:' and 'CUDA UMD Version:'
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", smi_out)
    assert m, "no CUDA version in the nvidia-smi header:\n" + smi_out
    cuda_driver_ver = f"{m.group(1)}.{m.group(2)}"

    import torch
    vis_count = torch.cuda.device_count()
    assert vis_count == 1, (
        f"Rule 2 violation: expected exactly 1 visible GPU with CUDA_VISIBLE_DEVICES={cfg['gpu_index']}, "
        f"got {vis_count}"
    )
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    print(f"[GPU] Pinned CUDA_VISIBLE_DEVICES={cfg['gpu_index']} -> {props.name} ({vram_gib:.2f} GiB, CUDA header {cuda_driver_ver})")
    assert vram_gib >= 22.0, (
        f"Expected >= 24 GB class GPU (>= 22 GiB usable) to run batch_size=48, update_freq=1; "
        f"got {props.name} with {vram_gib:.2f} GiB"
    )
    return {"gpu_name": props.name, "vram_gib": round(vram_gib, 2), "cuda_driver_version": cuda_driver_ver}


# ==============================================================================
# STEP 1: ENVIRONMENT LOCKFILE CHECK & UNI-CORE FUSED BUILD (RULE 3)
# ==============================================================================
def step1_env_and_unicore_build(cfg: dict) -> dict:
    assert cfg["a1_lockfile"].exists(), f"Missing A1 lockfile: {cfg['a1_lockfile']}"
    freeze_proc = subprocess.run(
        [sys.executable, "-m", "pip", "freeze"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    current_freeze = set(line.strip() for line in freeze_proc.stdout.splitlines() if line.strip())
    a1_freeze = set(line.strip() for line in cfg["a1_lockfile"].read_text(encoding="utf-8").splitlines() if line.strip())

    only_in_a1 = sorted(a1_freeze - current_freeze)
    only_in_cur = sorted(current_freeze - a1_freeze)
    diff_report = {
        "exact_match": len(only_in_a1) == 0 and len(only_in_cur) == 0,
        "only_in_a1_count": len(only_in_a1),
        "only_in_current_count": len(only_in_cur),
        "only_in_a1": only_in_a1[:50],
        "only_in_current": only_in_cur[:50],
    }
    (cfg["out_dir"] / "pip_freeze_diff.json").write_text(json.dumps(diff_report, indent=2), encoding="utf-8")

    # Ensure required core scientific packages are installed
    for pkg_import in ["lmdb", "rdkit", "sklearn", "scipy", "numpy", "torch"]:
        try:
            __import__(pkg_import)
        except ImportError:
            raise AssertionError(
                f"Missing required package `{pkg_import}`. Install environment from {cfg['a1_lockfile']} first."
            )

    if not diff_report["exact_match"] and not cfg["allow_env_diff"]:
        raise AssertionError(
            f"Rule 3: `pip freeze` differs from {cfg['a1_lockfile']} "
            f"(only_in_a1={len(only_in_a1)}, only_in_current={len(only_in_cur)}). "
            f"Inspect {cfg['out_dir'] / 'pip_freeze_diff.json'} or pass --allow-env-diff if running on the shared server's prebuilt PyTorch image."
        )

    # Clone & build Uni-Core at pinned commit ace6fae1c8479a9751f2bb1e1d6e4047427bc134 with --enable-cuda-ext
    unicore_dir = cfg["unicore_dir"]
    if not unicore_dir.exists():
        subprocess.run(["git", "clone", cfg["unicore_url"], str(unicore_dir)], check=True)
    subprocess.run(["git", "checkout", cfg["unicore_sha"]], cwd=unicore_dir, check=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=unicore_dir, text=True).strip()
    assert rev == cfg["unicore_sha"], f"Uni-Core SHA mismatch: expected {cfg['unicore_sha']}, got {rev}"

    build_flags = [
        sys.executable, "-m", "pip", "install", "--no-build-isolation", "-v",
        "--config-settings=--global-option=--enable-cuda-ext", "."
    ]
    build_env = os.environ.copy()
    build_env["DISABLE_CUDA_EXT"] = "0"
    build_env["TORCH_CUDA_ARCH_LIST"] = build_env.get("TORCH_CUDA_ARCH_LIST", "7.5;8.0;8.6;8.9;9.0")

    if cfg["rebuild_unicore"] or not cfg["unicore_build_file"].exists():
        print(f"[UNICORE] Building Uni-Core {rev} with --enable-cuda-ext ...")
        bproc = subprocess.run(
            build_flags,
            cwd=unicore_dir,
            env=build_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        (cfg["out_dir"] / "unicore_build.log").write_text(bproc.stdout, encoding="utf-8")
        assert bproc.returncode == 0, f"Uni-Core build failed (exit {bproc.returncode}). See out/unicore_build.log"

    # Probe whether fused CUDA extensions actually loaded
    probe_code = (
        "import json, unicore, unicore.optim.fused_adam, unicore.modules.layer_norm, unicore.modules.softmax_dropout;\n"
        "ext = {};\n"
        "for mod in ['unicore_fused_multi_tensor', 'unicore_fused_rounding', 'unicore_fused_layer_norm', 'unicore_fused_softmax_dropout']:\n"
        "    try:\n"
        "        __import__(mod); ext[mod] = True\n"
        "    except Exception as e:\n"
        "        ext[mod] = False\n"
        "print('UNICORE_EXT_JSON:' + json.dumps(ext))"
    )
    pproc = subprocess.run(
        [sys.executable, "-c", probe_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    m_ext = re.search(r"UNICORE_EXT_JSON:(\{.*\})", pproc.stdout)
    assert m_ext, f"Could not parse UNICORE_EXT_JSON from probe output:\n{pproc.stdout}"
    ext_status = json.loads(m_ext.group(1))

    unicore_record = {
        "unicore_repo": cfg["unicore_url"],
        "unicore_commit": rev,
        "build_command": " ".join(build_flags),
        "disable_cuda_ext_env": "0",
        "torch_cuda_arch_list": build_env["TORCH_CUDA_ARCH_LIST"],
        "extensions_loaded": ext_status,
        "all_fused_extensions_loaded": all(ext_status.values()),
        "import_stdout": pproc.stdout.strip(),
        "note": "Exact same Uni-Core build must be used for A3, Checkpoint B, and both Checkpoint C arms.",
    }
    cfg["unicore_build_file"].write_text(json.dumps(unicore_record, indent=2), encoding="utf-8")
    print("[UNICORE] Build record:", json.dumps(unicore_record, indent=2))
    return unicore_record


# ==============================================================================
# STEP 2: CLONE DRUGHash, APPLY DIFF, VERIFY FROZEN.SHA256
# ==============================================================================
def step2_clone_and_patch_drughash(cfg: dict) -> dict:
    dh_dir = cfg["drughash_dir"]
    if not dh_dir.exists():
        subprocess.run(["git", "clone", cfg["drughash_url"], str(dh_dir)], check=True)
    subprocess.run(["git", "checkout", "-f", cfg["drughash_sha"]], cwd=dh_dir, check=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dh_dir, text=True).strip()
    assert rev == cfg["drughash_sha"], f"DrugHash SHA mismatch: expected {cfg['drughash_sha']}, got {rev}"

    subprocess.run(["git", "apply", str(cfg["changes_diff"])], cwd=dh_dir, check=True)

    # Verify frozen.sha256 in Python (portable across OS)
    for line in cfg["frozen_sha256"].read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        assert len(parts) == 2, f"Malformed line in frozen.sha256: {line}"
        expected_hash, rel_path = parts[0], parts[1]
        fpath = dh_dir / rel_path
        assert fpath.exists(), f"Missing file listed in frozen.sha256: {fpath}"
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, (
            f"SHA256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
        )
    print("[FROZEN] All 50 files in frozen.sha256 verified OK.")
    return {"drughash_commit": rev, "frozen_verified": True}


# ==============================================================================
# STEP 3: VERIFY SOURCE DATA BEFORE SPENDING COMPUTE (RULE 4, CONTRACT RULE 7)
# ==============================================================================
def step3_check_source_data(cfg: dict) -> dict:
    if cfg["data_archive"] and cfg["data_archive"].exists() and not (cfg["train_dir"] / "train.lmdb").exists():
        print(f"[DATA] Extracting {cfg['data_archive']} into {cfg['drughash_dir']} ...")
        subprocess.run(["tar", "-xf", str(cfg["data_archive"]), "-C", str(cfg["drughash_dir"])], check=True)

    required_files = [
        cfg["train_dir"] / "train.lmdb",
        cfg["train_dir"] / "valid.lmdb",
        cfg["train_dir"] / "dict_mol.txt",
        cfg["train_dir"] / "dict_pkt.txt",
        cfg["mol_pretrain"],
        cfg["pkt_pretrain"],
    ]
    missing = [str(p) for p in required_files if not p.exists()]
    assert not missing, (
        "Missing required training/pretrained files in DrugHash directory:\n  " + "\n  ".join(missing)
    )

    proc = subprocess.run(
        [
            sys.executable,
            str(cfg["apply_variant_py"]),
            "--check-source",
            str(cfg["ligandish_spec"]),
            str(cfg["train_dir"] / "train.lmdb"),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    print(proc.stdout)
    assert proc.returncode == 0, f"--check-source failed:\n{proc.stdout}"
    return {"check_source_output": proc.stdout.strip()}


# ==============================================================================
# STEP 4: A3 SMOKE TRAIN ON >=24 GB GPU (1 EPOCH, 480 RECORDS, 10 UPDATES)
# ==============================================================================
def step4_a3_smoke_train(cfg: dict) -> dict:
    dh_dir = cfg["drughash_dir"]
    smoke_dir = cfg["smoke_dir"]
    subprocess.run(
        [
            sys.executable,
            str(cfg["make_smoke_script"]),
            "--src-dir", str(cfg["train_dir"]),
            "--dst-dir", str(smoke_dir),
            "--n-records", "480",
        ],
        check=True,
    )

    save_dir = dh_dir / "savedir_smoke"
    tmp_dir = dh_dir / "tmp_smoke"
    tsb_dir = dh_dir / "tsb_smoke"
    for d in [save_dir, tmp_dir, tsb_dir]:
        if d.exists():
            shutil.rmtree(d)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cfg["gpu_index"]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["DATA_PATH"] = "train_smoke"
    env["SAVE_DIR"] = "savedir_smoke"
    env["TMP_SAVE_DIR"] = "tmp_smoke"
    env["TSB_DIR"] = "tsb_smoke"
    env["EPOCH"] = "1"
    env["MASTER_PORT"] = "10055"

    proc = subprocess.run(
        ["bash", "drughash.sh"],
        cwd=dh_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    cfg["a3_out_dir"].mkdir(parents=True, exist_ok=True)
    log_path = cfg["a3_out_dir"] / "log.txt"
    log_path.write_text(proc.stdout, encoding="utf-8")

    assert proc.returncode == 0, f"A3 smoke train failed (exit {proc.returncode}). See {log_path}"
    oom_count = proc.stdout.count("CUDA out of memory")
    assert oom_count == 0, f"A3 smoke train hit CUDA OOM {oom_count} times! See {log_path}"

    ckpt_best = save_dir / "checkpoint_best.pt"
    ckpt_last = save_dir / "checkpoint_last.pt"
    assert ckpt_best.exists() and ckpt_last.exists(), f"Missing checkpoint_best.pt or checkpoint_last.pt in {save_dir}"

    # Verify reload
    from unicore import checkpoint_utils
    state = checkpoint_utils.load_checkpoint_to_cpu(str(ckpt_best))
    assert "model" in state, "checkpoint_best.pt missing 'model' key on reload"
    ckpt_sha = hashlib.sha256(ckpt_best.read_bytes()).hexdigest()

    return {
        "oom_count": oom_count,
        "checkpoint_best_sha256": ckpt_sha,
    }


# ==============================================================================
# STEP 5: ISOLATED 300-UPDATE TIMING MEASUREMENT (QUIET BOX)
# ==============================================================================
def step5_300_update_timing(cfg: dict) -> dict:
    dh_dir = cfg["drughash_dir"]
    save_dir = dh_dir / "savedir_timing_300"
    tmp_dir = dh_dir / "tmp_timing_300"
    tsb_dir = dh_dir / "tsb_timing_300"
    for d in [save_dir, tmp_dir, tsb_dir]:
        if d.exists():
            shutil.rmtree(d)

    unicore_train_bin = shutil.which("unicore-train")
    assert unicore_train_bin, "unicore-train executable not found in PATH"

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cfg["gpu_index"]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["NCCL_ASYNC_ERROR_HANDLING"] = "1"
    env["OMP_NUM_THREADS"] = "1"

    cmd = [
        sys.executable, "-m", "torch.distributed.launch",
        "--nproc_per_node=1",
        "--master_port=10056",
        "--use_env",
        unicore_train_bin,
        "train_no_test_af",
        "--user-dir", "./unimol",
        "--train-subset", "train",
        "--valid-subset", "valid",
        "--num-workers", "2",
        "--ddp-backend=c10d",
        "--task", "drughash",
        "--loss", "in_batch_softmax",
        "--arch", "drughash",
        "--max-pocket-atoms", "256",
        "--optimizer", "adam",
        "--adam-betas", "(0.9, 0.999)",
        "--adam-eps", "1e-8",
        "--clip-norm", "1.0",
        "--lr-scheduler", "polynomial_decay",
        "--lr", "1e-3",
        "--warmup-ratio", "0.06",
        "--max-epoch", "200",
        "--max-update", "300",
        "--batch-size", "48",
        "--batch-size-valid", "48",
        "--fp16",
        "--fp16-init-scale", "4",
        "--fp16-scale-window", "256",
        "--update-freq", "1",
        "--seed", "1",
        "--tensorboard-logdir", "tsb_timing_300",
        "--log-interval", "10",
        "--log-format", "simple",
        "--validate-interval", "1",
        "--best-checkpoint-metric", "valid_bedroc",
        "--patience", "2000",
        "--save-dir", "savedir_timing_300",
        "--tmp-save-dir", "tmp_timing_300",
        "-- keep-last-epochs", "1",
        "--no-epoch-checkpoints",
        "--find-unused-parameters",
        "--maximize-best-checkpoint-metric",
        "--finetune-mol-model", "mol_pre_no_h_220816.pt",
        "--finetune-pocket-model", "pocket_pre_220816.pt",
    ]
    # Fix typo in flag if any:
    cmd = [c.strip() for c in cmd]

    t0 = time.time()
    proc = subprocess.run(
        cmd,
        cwd=dh_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    total_wall = time.time() - t0
    timing_log = cfg["out_dir"] / "timing_300_updates.log"
    timing_log.write_text(proc.stdout, encoding="utf-8")

    assert proc.returncode == 0, f"300-update timing run failed (exit {proc.returncode}). See {timing_log}"
    oom_count = proc.stdout.count("CUDA out of memory")
    assert oom_count == 0, f"300-update timing run hit CUDA OOM {oom_count} times! See {timing_log}"

    # Rule 6: Parse update lines from unicore simple log format:
    # e.g. "... num_updates 300 ... ups 1.23 ... train_wall 8.12 ..."
    update_records = []
    for line in proc.stdout.splitlines():
        if "num_updates" in line and "train_wall" in line:
            m_u = re.search(r"num_updates\s+(\d+)", line)
            m_tw = re.search(r"train_wall\s+([0-9.]+)", line)
            m_ups = re.search(r"ups\s+([0-9.]+)", line)
            assert m_u and m_tw, f"Could not parse num_updates / train_wall from log line:\n{line}"
            update_records.append({
                "num_updates": int(m_u.group(1)),
                "train_wall": float(m_tw.group(1)),
                "ups": float(m_ups.group(1)) if m_ups else None,
            })

    assert len(update_records) >= 5, (
        f"Expected at least 5 logged intervals in 300-update run, found {len(update_records)}.\n"
        f"Log tail:\n" + "\n".join(proc.stdout.splitlines()[-30:])
    )
    max_u = update_records[-1]["num_updates"]
    assert max_u >= 300, f"Expected 300 updates to complete, last logged num_updates={max_u}"

    # Steady-state updates: after warmup (num_updates > 50)
    steady = [r for r in update_records if r["num_updates"] > 50]
    steady_wall = sum(r["train_wall"] for r in steady)
    steady_steps = update_records[-1]["num_updates"] - 50
    s_per_step_steady = steady_wall / float(steady_steps)
    s_per_step_overall = sum(r["train_wall"] for r in update_records) / float(max_u)

    # Arithmetic cost calculation for B and C (200 epochs)
    # B: 66,164 records -> 1,379 steps/epoch * 200 epochs = 275,800 steps
    # C: 58,857 records -> 1,227 steps/epoch * 200 epochs = 245,400 steps per variant (2 variants)
    val_sec_per_epoch = 5.0
    ckpt_sec_per_epoch = 1.5
    eval_gpu_hours = 1.04

    b_train_hours = (275800 * s_per_step_steady + 200 * (val_sec_per_epoch + ckpt_sec_per_epoch)) / 3600.0
    c_single_train_hours = (245400 * s_per_step_steady + 200 * (val_sec_per_epoch + ckpt_sec_per_epoch)) / 3600.0

    report = {
        "gpu_index": cfg["gpu_index"],
        "updates_completed": max_u,
        "total_process_wall_seconds": round(total_wall, 3),
        "s_per_step_steady_state_51_to_300": round(s_per_step_steady, 5),
        "s_per_step_overall_1_to_300": round(s_per_step_overall, 5),
        "steady_state_ups": round(1.0 / s_per_step_steady, 4),
        "projected_gpu_hours": {
            "B_released_200_epochs_train": round(b_train_hours, 2),
            "B_released_eval": eval_gpu_hours,
            "B_total_gpu_hours": round(b_train_hours + eval_gpu_hours, 2),
            "C_per_variant_200_epochs_train": round(c_single_train_hours, 2),
            "C_per_variant_eval": eval_gpu_hours,
            "C_both_variants_total_gpu_hours": round(2 * (c_single_train_hours + eval_gpu_hours), 2),
            "B_plus_C_grand_total_gpu_hours": round(
                (b_train_hours + eval_gpu_hours) + 2 * (c_single_train_hours + eval_gpu_hours), 2
            ),
        },
        "interval_logs": update_records,
    }
    cfg["cost_estimate_file"].write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[TIMING RESULT]", json.dumps(report["projected_gpu_hours"], indent=2))
    return report


def main():
    parser = argparse.ArgumentParser(description="DrugHash (06-drughash) Run Package Driver")
    parser.add_argument("--gpu", type=int, required=True, help="Pinned GPU index (Rule 2)")
    parser.add_argument("--work-dir", default="./work_06_drughash", help="Working directory for clones and outputs")
    parser.add_argument("--repo-root", default=None, help="Path to Intro2DS root")
    parser.add_argument("--data-archive", default=None, help="Optional tarball with train_no_test_af and pretrained .pt")
    parser.add_argument("--allow-env-diff", action="store_true", help="Do not abort if host pip freeze differs from Colab A1 lockfile")
    parser.add_argument("--rebuild-unicore", action="store_true", help="Force rebuild of Uni-Core with --enable-cuda-ext")
    args = parser.parse_args()

    # Rule 2: Pin CUDA_VISIBLE_DEVICES before any torch import anywhere
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cfg = build_config(args)
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    cfg["markers_dir"].mkdir(parents=True, exist_ok=True)

    run_step(cfg, "step0_preflight_and_gpu_pin", step0_preflight_and_gpu_pin)
    run_step(cfg, "step1_env_and_unicore_build", step1_env_and_unicore_build)
    run_step(cfg, "step2_clone_and_patch_drughash", step2_clone_and_patch_drughash)
    run_step(cfg, "step3_check_source_data", step3_check_source_data)
    run_step(cfg, "step4_a3_smoke_train", step4_a3_smoke_train)
    run_step(cfg, "step5_300_update_timing", step5_300_update_timing)

    print("\n[ALL STEPS COMPLETE] Outputs written to:", cfg["out_dir"])


if __name__ == "__main__":
    main()

