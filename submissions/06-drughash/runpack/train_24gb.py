#!/usr/bin/env python3
"""
Unified >=24 GB GPU Driver for DrugHash (06-drughash):
Supports all stages (a3, B, C1, C2) on a rented >=24 GB GPU with automatic
resume from `checkpoint_last.pt`, variant dataset construction & verification,
DUD-E + LIT-PCBA evaluation, and schema-compliant `summary.json` generation.

Usage examples:
  python train_24gb.py --stage a3 --gpu 0 --work-dir /workspace/work_06_drughash --data-archive /workspace/data
  python train_24gb.py --stage B  --gpu 0 --work-dir /workspace/work_06_drughash --eval-data-dir /workspace/eval_data
  python train_24gb.py --stage C1 --gpu 0 --work-dir /workspace/work_06_drughash --eval-data-dir /workspace/eval_data
  python train_24gb.py --stage C2 --gpu 0 --work-dir /workspace/work_06_drughash --eval-data-dir /workspace/eval_data
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Optional

RUNPACK_DIR = Path(__file__).resolve().parent
if str(RUNPACK_DIR) not in sys.path:
    sys.path.insert(0, str(RUNPACK_DIR))

from run_package import (  # noqa: E402
    build_config,
    get_nvidia_smi,
    run_step,
    step0_preflight_and_gpu_pin,
    step1_env_and_unicore_build,
    step2_clone_and_patch_drughash,
    step3_check_source_data,
    step4_a3_smoke_train,
    step5_300_update_timing,
    terminate_process_tree,
)

# ==============================================================================
# STAGE SPECIFICATIONS (contract-aligned paths, digests, and ports)
# ==============================================================================
STAGE_SPECS: dict[str, dict[str, Any]] = {
    "a3": {
        "stage_name": "A3_smoke",
        "description": "A3 1-epoch smoke train (batch_size=48) + isolated 300-update timing",
    },
    "B": {
        "stage_name": "B_retrain_released",
        "split_id": "released",
        "data_subdir": "train_no_test_af",
        "expected_digest": "a6241dbbed25dacdc8952b4aa4d2b221f996420f4a218a1d29b90b50a0c09d08",
        "expected_rows": 66164,
        "spec_rel": None,
        "save_subdir": "savedir_B_released",
        "tmp_subdir": "tmp_B_released",
        "tsb_subdir": "tsb_B_released",
        "out_rel": "B_retrain_released",
        "master_port": "10061",
    },
    "C1": {
        "stage_name": "C_retrain_variants",
        "split_id": "drugclip_train_ligandish",
        "data_subdir": "train_c_ligandish",
        "expected_digest": "1fff7a000582bbedd69ce2da9bd08f316619188d23d21811ac14bf2176b22813",
        "expected_rows": 58857,
        "spec_rel": "splits/specs/drugclip_train_ligandish/drugclip_train_ligandish.json.gz",
        "save_subdir": "savedir_C_ligandish",
        "tmp_subdir": "tmp_C_ligandish",
        "tsb_subdir": "tsb_C_ligandish",
        "out_rel": "C_retrain_variants/drugclip_train_ligandish",
        "master_port": "10062",
    },
    "C2": {
        "stage_name": "C_retrain_variants",
        "split_id": "drugclip_train_ligandish_matched",
        "data_subdir": "train_c_ligandish_matched",
        "expected_digest": "e2f557ee068af3b1750825cb10caecacfa5907f06bc43b8b1d740b5da6cce909",
        "expected_rows": 58857,
        "spec_rel": "splits/specs/drugclip_train_ligandish_matched/drugclip_train_ligandish_matched.json.gz",
        "save_subdir": "savedir_C_ligandish_matched",
        "tmp_subdir": "tmp_C_ligandish_matched",
        "tsb_subdir": "tsb_C_ligandish_matched",
        "out_rel": "C_retrain_variants/drugclip_train_ligandish_matched",
        "master_port": "10063",
    },
}

METRIC_COLS = ("auroc", "bedroc", "ef_0.005", "ef_0.01", "ef_0.02", "ef_0.05")
CHECKPOINT_RULE_SOURCE = (
    "assignments/06-drughash.md and drughash.sh "
    "(--best-checkpoint-metric valid_bedroc --maximize-best-checkpoint-metric)"
)


def sha256_file(path: Path) -> str:
    """Compute hex SHA-256 of a file using 1 MiB chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_frozen_sha256(dh_dir: Path, frozen_file: Path) -> None:
    """Verify every file listed in `code/frozen.sha256` against `dh_dir`."""
    assert frozen_file.exists(), f"Missing frozen.sha256: {frozen_file}"
    checked = 0
    for raw_line in frozen_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        assert len(parts) == 2, f"Malformed line in {frozen_file}: {line}"
        expected_hash, rel_path = parts[0], parts[1]
        fpath = dh_dir / rel_path
        assert fpath.exists(), f"Missing file listed in frozen.sha256: {fpath}"
        actual_hash = sha256_file(fpath)
        assert actual_hash == expected_hash, (
            f"frozen.sha256 mismatch for {rel_path}: expected {expected_hash}, got {actual_hash}"
        )
        checked += 1
    assert checked >= 3, f"Expected >=3 files in frozen.sha256, checked {checked}"
    print(f"[FROZEN] Verified {checked} files against {frozen_file.name}.")


def _link_or_copy(src: Path, dst: Path) -> None:
    """Create symlink `dst -> src` (falling back to copy if symlink is unsupported)."""
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
        print(f"[LINK] {dst} -> {src}")
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
        print(f"[COPY] {src} -> {dst}")


def _extract_archive_into(archive_path: Path, target_dir: Path) -> None:
    print(f"[EXTRACT] {archive_path} -> {target_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    if archive_path.name.lower().endswith(".zip"):
        shutil.unpack_archive(str(archive_path), str(target_dir))
    else:
        subprocess.run(["tar", "-xf", str(archive_path), "-C", str(target_dir)], check=True)


def get_runtime_env_info(cfg: dict) -> dict[str, str]:
    """Read live Python/PyTorch/CUDA/GPU strings after `step0` has pinned CUDA_VISIBLE_DEVICES."""
    smi_out = get_nvidia_smi(cfg["gpu_index"])
    m_drv = re.search(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)", smi_out)
    cuda_ver = m_drv.group(1) if m_drv else "unknown"

    import torch  # type: ignore  # Deferred import per RUNPACK Rule 2

    props = torch.cuda.get_device_properties(0)
    vram_mib = int(props.total_memory // (1024 * 1024))
    return {
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda or cuda_ver),
        "gpu": f"{props.name}, {vram_mib} MiB",
    }


def load_unicore_build_info(cfg: dict) -> dict[str, Any]:
    build_file = cfg["unicore_build_file"]
    if build_file.exists():
        return json.loads(build_file.read_text(encoding="utf-8"))
    return {}


# ==============================================================================
# VARIANT DATASET BUILDER (C1 / C2)
# ==============================================================================
def build_variant_dataset(cfg: dict, spec: dict[str, Any]) -> dict[str, Any]:
    """Build and verify a Checkpoint C variant LMDB using `tools/apply_variant.py`."""
    if spec["spec_rel"] is None:
        return {"split_id": spec["split_id"], "content_digest": spec["expected_digest"]}

    dh_dir = cfg["drughash_dir"]
    released_dir = cfg["train_dir"]
    released_train = released_dir / "train.lmdb"
    assert released_train.exists(), f"Missing released train.lmdb: {released_train}"

    spec_path = cfg["repo_root"] / spec["spec_rel"]
    if not spec_path.exists():
        spec_path = cfg["runpack_dir"] / spec["spec_rel"]
    assert spec_path.exists(), f"Missing variant spec file: {spec_path}"

    variant_dir = dh_dir / spec["data_subdir"]
    variant_dir.mkdir(parents=True, exist_ok=True)
    variant_train = variant_dir / "train.lmdb"

    for aux_name in ("valid.lmdb", "dict_mol.txt", "dict_pkt.txt"):
        src_aux = released_dir / aux_name
        assert src_aux.exists(), f"Missing released auxiliary file: {src_aux}"
        _link_or_copy(src_aux, variant_dir / aux_name)

    marker = cfg["markers_dir"] / f"variant_{spec['split_id']}.done"
    if marker.exists() and variant_train.exists():
        print(f"[SKIP] Variant dataset {spec['split_id']} already built (marker: {marker})")
        return {"split_id": spec["split_id"], "content_digest": spec["expected_digest"]}

    if variant_train.exists():
        shutil.rmtree(variant_train) if variant_train.is_dir() else variant_train.unlink()

    cmd = [
        sys.executable,
        str(cfg["apply_variant_py"]),
        str(spec_path),
        str(released_train),
        str(variant_train),
    ]
    print(f"[VARIANT] Running: {' '.join(cmd)}")
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout)
    assert proc.returncode == 0, f"apply_variant.py failed (exit {proc.returncode}):\n{proc.stdout}"

    # Verify reported digest matches expected manifest digest
    m_dig = re.search(r"digest\s+([0-9a-f]{64})", proc.stdout, flags=re.IGNORECASE)
    if not m_dig:
        # Fallback: verify via --check-source if output text differs
        chk = subprocess.run(
            [sys.executable, str(cfg["apply_variant_py"]), "--check-source", str(spec_path), str(released_train)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert chk.returncode == 0, f"Variant verification check failed:\n{proc.stdout}\n{chk.stdout}"
    else:
        got_digest = m_dig.group(1).lower()
        assert got_digest == spec["expected_digest"], (
            f"Variant {spec['split_id']} digest mismatch! Expected {spec['expected_digest']}, got {got_digest}\n"
            f"Full output:\n{proc.stdout}"
        )

    assert variant_train.exists(), f"Variant output missing after apply_variant.py: {variant_train}"
    marker.write_text(f"digest={spec['expected_digest']}\n", encoding="utf-8")
    return {"split_id": spec["split_id"], "content_digest": spec["expected_digest"]}


# ==============================================================================
# EVALUATION DATA PREPARATION (DUD-E & LIT-PCBA)
# ==============================================================================
def _clean_stray_files(parent_dir: Path) -> None:
    """Remove non-directory stray entries directly under `parent_dir` (upstream uses os.listdir)."""
    if not parent_dir.is_dir():
        return
    for entry in parent_dir.iterdir():
        if entry.is_file() or (entry.is_symlink() and not entry.is_dir()):
            print(f"[EVAL_DATA] Removing stray file {entry}")
            entry.unlink()


def prepare_eval_data(dh_dir: Path, eval_data_dir: Optional[Path]) -> None:
    """Ensure `./data/DUD-E/raw/all` (102 targets) and `./data/lib-pcba/raw/lit_pcba` (15 targets) exist."""
    data_root = dh_dir / "data"
    data_root.mkdir(parents=True, exist_ok=True)
    dude_raw = data_root / "DUD-E" / "raw" / "all"
    pcba_raw = data_root / "lib-pcba" / "raw" / "lit_pcba"

    if eval_data_dir is not None:
        assert eval_data_dir.exists(), f"--eval-data-dir does not exist: {eval_data_dir}"
        # Map DUD-E
        if not dude_raw.exists():
            for cand in (
                eval_data_dir / "DUD-E",
                eval_data_dir / "dude",
                eval_data_dir / "data" / "DUD-E",
            ):
                if cand.is_dir():
                    _link_or_copy(cand, data_root / "DUD-E")
                    break
            if not dude_raw.exists() and (eval_data_dir / "raw" / "all").is_dir():
                _link_or_copy(eval_data_dir / "raw" / "all", dude_raw)
            if not dude_raw.exists():
                for arc in ("DUD-E.zip", "DUD-E.tar.gz", "DUD-E.tgz", "DUD-E.tar"):
                    if (eval_data_dir / arc).is_file():
                        _extract_archive_into(eval_data_dir / arc, data_root)
                        break

        # Map LIT-PCBA -> upstream's exact `./data/lib-pcba/raw/lit_pcba` spelling
        if not pcba_raw.exists():
            for cand in (
                eval_data_dir / "lib-pcba",
                eval_data_dir / "lit-pcba",
                eval_data_dir / "lit_pcba",
                eval_data_dir / "data" / "lib-pcba",
            ):
                if (cand / "raw" / "lit_pcba").is_dir():
                    _link_or_copy(cand, data_root / "lib-pcba")
                    break
                if cand.is_dir() and (cand / "ADRB2").is_dir():
                    pcba_raw.parent.mkdir(parents=True, exist_ok=True)
                    _link_or_copy(cand, pcba_raw)
                    break
            if not pcba_raw.exists():
                for arc in (
                    "lib-pcba.zip",
                    "lib-pcba.tar.gz",
                    "lit-pcba.zip",
                    "lit-pcba.tar.gz",
                    "lit_pcba.zip",
                    "lit_pcba.tar.gz",
                ):
                    if (eval_data_dir / arc).is_file():
                        _extract_archive_into(eval_data_dir / arc, data_root)
                        if not pcba_raw.exists() and (data_root / "lit-pcba" / "raw" / "lit_pcba").is_dir():
                            _link_or_copy(data_root / "lit-pcba" / "raw" / "lit_pcba", pcba_raw)
                        elif not pcba_raw.exists() and (data_root / "lit_pcba").is_dir():
                            pcba_raw.parent.mkdir(parents=True, exist_ok=True)
                            _link_or_copy(data_root / "lit_pcba", pcba_raw)
                        break

    _clean_stray_files(dude_raw)
    _clean_stray_files(pcba_raw)

    assert dude_raw.is_dir(), f"Missing DUD-E benchmark directory: {dude_raw}. Pass --eval-data-dir."
    assert pcba_raw.is_dir(), f"Missing LIT-PCBA benchmark directory: {pcba_raw}. Pass --eval-data-dir."

    dude_targets = sorted(d.name for d in dude_raw.iterdir() if d.is_dir())
    pcba_targets = sorted(d.name for d in pcba_raw.iterdir() if d.is_dir())
    assert len(dude_targets) == 102, f"Expected 102 DUD-E target directories in {dude_raw}, found {len(dude_targets)}"
    assert len(pcba_targets) == 15, f"Expected 15 LIT-PCBA target directories in {pcba_raw}, found {len(pcba_targets)}"
    print(f"[EVAL_DATA] Verified DUD-E ({len(dude_targets)} targets) and LIT-PCBA ({len(pcba_targets)} targets).")


# ==============================================================================
# PERSISTENT RUN STATE & TRAINING LOOP (AUTO-RESUME VIA checkpoint_last.pt)
# ==============================================================================
def _load_run_state(state_path: Path, spec: dict[str, Any], epochs: int) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {
        "stage_name": spec["stage_name"],
        "split_id": spec["split_id"],
        "epochs": epochs,
        "resume_count": 0,
        "train_wall_seconds": 0.0,
        "eval_wall_seconds": 0.0,
        "completed_training": False,
        "checkpoint_best_sha256": None,
        "sessions": [],
    }


def _save_run_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_training_stage(cfg: dict, spec: dict[str, Any], epochs: int) -> dict[str, Any]:
    """Run full training via verbatim `drughash.sh`, automatically resuming from `checkpoint_last.pt`."""
    dh_dir = cfg["drughash_dir"]
    verify_frozen_sha256(dh_dir, cfg["frozen_sha256"])

    stage_out = cfg["out_dir"] / spec["out_rel"]
    stage_out.mkdir(parents=True, exist_ok=True)
    state_path = stage_out / "run_state.json"
    state = _load_run_state(state_path, spec, epochs)

    save_dir = dh_dir / spec["save_subdir"]
    tmp_dir = dh_dir / spec["tmp_subdir"]
    tsb_dir = dh_dir / spec["tsb_subdir"]
    for d in (save_dir, tmp_dir, tsb_dir):
        d.mkdir(parents=True, exist_ok=True)

    ckpt_best = save_dir / "checkpoint_best.pt"
    ckpt_last = save_dir / "checkpoint_last.pt"

    if state.get("completed_training") and ckpt_best.exists():
        print(f"[SKIP] Training already completed for {spec['split_id']} ({ckpt_best})")
        return state

    is_resume = ckpt_last.exists()
    if is_resume:
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
        print(f"[RESUME] Found {ckpt_last}; resuming training (resume #{state['resume_count']}).")
    else:
        print(f"[TRAIN] Starting fresh {epochs}-epoch training for {spec['split_id']} (batch_size=48, update_freq=1).")

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = cfg["gpu_index"]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["DATA_PATH"] = spec["data_subdir"]
    env["SAVE_DIR"] = str(save_dir)
    env["TMP_SAVE_DIR"] = str(tmp_dir)
    env["TSB_DIR"] = str(tsb_dir)
    env["EPOCH"] = str(epochs)
    env["MASTER_PORT"] = spec["master_port"]

    train_log = stage_out / "train.log"
    session_idx = len(state["sessions"]) + 1
    session_lines: list[str] = []
    start_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t0 = time.monotonic()
    rc = -1

    proc = subprocess.Popen(
        ["bash", "drughash.sh"],
        cwd=dh_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    try:
        with train_log.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== SESSION {session_idx} START {start_utc} (resume={is_resume}, GPU={cfg['gpu_index']}) ===\n")
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                lf.write(line)
                session_lines.append(line)
            rc = proc.wait()
            end_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            lf.write(f"=== SESSION {session_idx} END {end_utc} (exit={rc}) ===\n")
    finally:
        terminate_process_tree(proc)
        session_wall = time.monotonic() - t0
        state["train_wall_seconds"] = round(float(state.get("train_wall_seconds", 0.0)) + session_wall, 3)
        state["sessions"].append({
            "session": session_idx,
            "resumed_from_checkpoint_last": is_resume,
            "gpu_index": cfg["gpu_index"],
            "start_utc": start_utc,
            "wall_seconds": round(session_wall, 3),
            "exit_code": rc,
        })
        _save_run_state(state_path, state)

    assert rc == 0, f"Training failed with exit code {rc}. Check {train_log} (checkpoint_last.pt preserved for resume)."
    session_text = "".join(session_lines)
    oom_count = session_text.count("CUDA out of memory")
    assert oom_count == 0, f"Training hit CUDA OOM {oom_count} times in session {session_idx}! See {train_log}"
    assert ckpt_best.exists() and ckpt_last.exists(), f"Missing checkpoint_best.pt or checkpoint_last.pt in {save_dir}"

    from unicore import checkpoint_utils  # type: ignore

    loaded = checkpoint_utils.load_checkpoint_to_cpu(str(ckpt_best))
    assert "model" in loaded, f"Invalid checkpoint_best.pt (missing 'model' key): {ckpt_best}"

    ckpt_sha = sha256_file(ckpt_best)
    state["completed_training"] = True
    state["checkpoint_best_sha256"] = ckpt_sha
    _save_run_state(state_path, state)
    print(f"[TRAIN DONE] checkpoint_best.pt sha256={ckpt_sha}")
    return state


# ==============================================================================
# EVALUATION STAGE (DUD-E & LIT-PCBA -> CSVs + METRIC MEANS + LOGS)
# ==============================================================================
def _mean_per_target_csv(csv_path: Path, expected_rows: int) -> dict[str, float]:
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == expected_rows, f"Expected {expected_rows} rows in {csv_path}, found {len(rows)}"
    means: dict[str, float] = {}
    for col in METRIC_COLS:
        vals = [float(r[col]) for r in rows]
        means[col] = sum(vals) / len(vals)
    return means


def run_eval_stage(
    cfg: dict,
    spec: dict[str, Any],
    eval_data_dir: Optional[Path],
    state: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Score `checkpoint_best.pt` on DUD-E and LIT-PCBA via verbatim `test.sh`."""
    dh_dir = cfg["drughash_dir"]
    verify_frozen_sha256(dh_dir, cfg["frozen_sha256"])
    prepare_eval_data(dh_dir, eval_data_dir)

    stage_out = cfg["out_dir"] / spec["out_rel"]
    stage_out.mkdir(parents=True, exist_ok=True)
    save_dir = dh_dir / spec["save_subdir"]
    ckpt_best = save_dir / "checkpoint_best.pt"
    assert ckpt_best.exists(), f"Missing trained checkpoint for evaluation: {ckpt_best}"
    if not state.get("checkpoint_best_sha256"):
        state["checkpoint_best_sha256"] = sha256_file(ckpt_best)

    eval_log = stage_out / "eval.log"
    results_dir = stage_out / "test_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.monotonic()
    with eval_log.open("w", encoding="utf-8") as lf:
        for task_name in ("DUDE", "PCBA"):
            header = f"=== START {task_name} (WEIGHT={ckpt_best}) ==="
            print(header)
            lf.write(header + "\n")

            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = cfg["gpu_index"]
            env["TASK"] = task_name
            env["WEIGHT_PATH"] = str(ckpt_best)
            env["RESULTS_PATH"] = str(results_dir)

            proc = subprocess.Popen(
                ["bash", "test.sh"],
                cwd=dh_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="")
                lf.write(line)
            rc = proc.wait()
            assert rc == 0, f"Evaluation {task_name} failed (exit {rc}). See {eval_log}"
            footer = f"=== END {task_name} (exit=0) ==="
            print(footer)
            lf.write(footer + "\n")

    eval_wall = time.monotonic() - t0
    state["eval_wall_seconds"] = round(eval_wall, 3)
    _save_run_state(stage_out / "run_state.json", state)

    make_pt = cfg["sub_dir"] / "code" / "make_per_target.py"
    if not make_pt.exists():
        make_pt = cfg["runpack_dir"] / "code" / "make_per_target.py"
    assert make_pt.exists(), f"Missing make_per_target.py: {make_pt}"

    dude_csv = stage_out / "per_target_DUDE.csv"
    pcba_csv = stage_out / "per_target_PCBA.csv"
    subprocess.run([sys.executable, str(make_pt), "DUDE", str(eval_log), str(dude_csv)], check=True)
    subprocess.run([sys.executable, str(make_pt), "PCBA", str(eval_log), str(pcba_csv)], check=True)

    dude_means = _mean_per_target_csv(dude_csv, 102)
    pcba_means = _mean_per_target_csv(pcba_csv, 15)

    # Combine train.log + eval.log into stage log.txt
    combined_log = stage_out / "log.txt"
    parts: list[str] = []
    train_log = stage_out / "train.log"
    if train_log.exists():
        parts.append(train_log.read_text(encoding="utf-8", errors="replace"))
    parts.append(eval_log.read_text(encoding="utf-8", errors="replace"))
    combined_log.write_text("\n".join(parts), encoding="utf-8")

    return state, {"DUDE": dude_means, "PCBA": pcba_means}


# ==============================================================================
# SCHEMA-COMPLIANT SUMMARY.JSON BUILDER (report_schema.json)
# ==============================================================================
def build_stage_summary(
    cfg: dict,
    spec: dict[str, Any],
    state: dict[str, Any],
    eval_metrics: dict[str, dict[str, float]],
    env_info: dict[str, str],
    unicore_info: dict[str, Any],
) -> dict[str, Any]:
    """Construct a stage `summary.json` matching `report_schema.json` and `validate_submission.py`."""
    total_sec = float(state.get("train_wall_seconds", 0.0)) + float(state.get("eval_wall_seconds", 0.0))
    total_hours = round(total_sec / 3600.0, 3)

    uc_sha = unicore_info.get("unicore_commit", cfg["unicore_sha"])
    fused_loaded = unicore_info.get("all_fused_extensions_loaded")
    fused_note = (
        f"Uni-Core commit {uc_sha}, all_fused_extensions_loaded={fused_loaded}"
        if unicore_info
        else f"Uni-Core commit {uc_sha}"
    )
    resume_cnt = int(state.get("resume_count", 0))

    summary: dict[str, Any] = {
        "model": "DrugHash",
        "assignee_id": "06-drughash",
        "stage": spec["stage_name"],
        "environment": {
            "python": env_info["python"],
            "torch": env_info["torch"],
            "cuda": env_info["cuda"],
            "gpu": env_info["gpu"],
            "lockfile": "A1_env/requirements.txt",
            "notes": (
                f"Trained {state.get('epochs', 200)} epochs on split `{spec['split_id']}` "
                f"({spec['expected_rows']} records) at batch_size=48, update_freq=1; "
                f"{fused_note}; resumed {resume_cnt} time(s) via checkpoint_last.pt."
            ),
        },
        "code": {
            "upstream_url": "https://github.com/nwod-edispu/DrugHash",
            "upstream_commit": cfg["drughash_sha"],
            "changes_diff_sha256": sha256_file(cfg["changes_diff"]),
            "changes_justified": True,
            "frozen_sha256_file": sha256_file(cfg["frozen_sha256"]),
        },
        "run": {
            "seed": 1,
            "checkpoint_rule": "best",
            "checkpoint_rule_source": CHECKPOINT_RULE_SOURCE,
            "checkpoint_sha256": state["checkpoint_best_sha256"],
            "epochs": int(state.get("epochs", 200)),
            "batch_size": 48,
            "update_freq": 1,
            "command_file": "code/run.sh",
            "wall_clock_hours": total_hours,
            "gpu_hours": total_hours,
        },
        "training_data": {
            "split_id": spec["split_id"],
            "files": [
                {
                    "path": "train.lmdb",
                    "content_digest": spec["expected_digest"],
                    "n_rows": spec["expected_rows"],
                }
            ],
        },
        "results": [
            {
                "benchmark": "DUD-E",
                "n_targets": 102,
                "per_target_csv": "per_target_DUDE.csv",
                "metrics": eval_metrics["DUDE"],
                "bedroc_alpha": 80.5,
            },
            {
                "benchmark": "LIT-PCBA",
                "n_targets": 15,
                "per_target_csv": "per_target_PCBA.csv",
                "metrics": eval_metrics["PCBA"],
                "bedroc_alpha": 80.5,
            },
        ],
        "problems": [],
    }

    if fused_loaded is False:
        summary["problems"].append(
            "Uni-Core CUDA extensions failed to load; fell back to standard PyTorch kernels (--allow-unicore-fallback)."
        )
    return summary


def sync_deliverables_to_submission(cfg: dict, spec: dict[str, Any]) -> None:
    """Copy `summary.json`, `per_target_*.csv`, and `log.txt` into `submissions/06-drughash/<out_rel>/`."""
    src_dir = cfg["out_dir"] / spec["out_rel"]
    dst_dir = cfg["sub_dir"] / spec["out_rel"]
    dst_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("summary.json", "per_target_DUDE.csv", "per_target_PCBA.csv", "log.txt"):
        src = src_dir / fname
        assert src.exists(), f"Missing deliverable in {src_dir}: {fname}"
        shutil.copy2(src, dst_dir / fname)
        print(f"[SYNC] Copied {src} -> {dst_dir / fname}")

    validator = cfg["repo_root"] / "scripts" / "validate_submission.py"
    if validator.exists():
        subprocess.run([sys.executable, str(validator), str(cfg["sub_dir"])], check=True)


# ==============================================================================
# MAIN CLI ENTRY POINT
# ==============================================================================
def main() -> None:
    parser = argparse.ArgumentParser(description="DrugHash (06-drughash) Unified >=24 GB GPU Driver")
    parser.add_argument("--stage", required=True, choices=["a3", "B", "C1", "C2"], help="Stage to execute")
    parser.add_argument("--gpu", type=int, required=True, help="Pinned GPU index (Rule 2)")
    parser.add_argument("--work-dir", default="./work_06_drughash", help="Persistent working directory")
    parser.add_argument("--repo-root", default=None, help="Path to Intro2DS root")
    parser.add_argument("--data-archive", default=None, help="Directory or archive with train_no_test_af and pretrained .pt")
    parser.add_argument("--eval-data-dir", default=None, help="Directory with DUD-E and lib-pcba (or lit_pcba) benchmarks")
    parser.add_argument("--epochs", type=int, default=200, help="Training epochs for B/C1/C2 (default: 200)")
    parser.add_argument("--timing-updates", type=int, default=300, help="Step 5 timing updates for stage a3 (default: 300)")
    parser.add_argument("--min-vram-gib", type=float, default=22.0, help="Minimum usable VRAM in GiB (default: 22.0)")
    parser.add_argument("--allow-env-diff", action="store_true", help="Allow core pip version mismatch vs Colab A1 lockfile")
    parser.add_argument("--rebuild-unicore", action="store_true", help="Force rebuild Uni-Core with --enable-cuda-ext")
    parser.add_argument("--allow-unicore-fallback", action="store_true", help="Fallback if Uni-Core --enable-cuda-ext fails")
    parser.add_argument("--skip-eval", action="store_true", help="Stop after training without running DUD-E/LIT-PCBA evaluation")
    parser.add_argument("--eval-only", action="store_true", help="Skip training and run evaluation on existing checkpoint_best.pt")
    parser.add_argument("--sync-to-submission", action="store_true", help="Copy final B/C deliverables to submissions/06-drughash/ and validate")
    args = parser.parse_args()

    # Keep upstream batch_size=48 unmodified on >=24 GB GPU
    args.batch_size_override = None

    # Rule 2: Pin CUDA_VISIBLE_DEVICES before any torch import anywhere
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cfg = build_config(args)
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    cfg["markers_dir"].mkdir(parents=True, exist_ok=True)

    # Always prepare & verify environment, Uni-Core build, DrugHash patch, and released training data
    run_step(cfg, "step0_preflight_and_gpu_pin", step0_preflight_and_gpu_pin, always_run=True)
    run_step(cfg, "step1_env_and_unicore_build", step1_env_and_unicore_build)
    run_step(cfg, "step2_clone_and_patch_drughash", step2_clone_and_patch_drughash)
    run_step(cfg, "step3_check_source_data", step3_check_source_data)

    if args.stage == "a3":
        run_step(cfg, "step4_a3_smoke_train", step4_a3_smoke_train)
        run_step(cfg, "step5_300_update_timing", step5_300_update_timing)
        print(f"\n[A3 COMPLETE] Outputs ready in: {cfg['out_dir']}")
        return

    spec = STAGE_SPECS[args.stage]
    eval_data_dir = Path(args.eval_data_dir).resolve() if args.eval_data_dir else None
    stage_out = cfg["out_dir"] / spec["out_rel"]
    stage_out.mkdir(parents=True, exist_ok=True)

    # Build C1/C2 variant train.lmdb if applicable
    build_variant_dataset(cfg, spec)

    if args.eval_only:
        state = _load_run_state(stage_out / "run_state.json", spec, args.epochs)
    else:
        state = run_training_stage(cfg, spec, args.epochs)

    if args.skip_eval:
        print(f"\n[TRAIN COMPLETE] --skip-eval set. Checkpoint in {cfg['drughash_dir'] / spec['save_subdir']}")
        return

    state, eval_metrics = run_eval_stage(cfg, spec, eval_data_dir, state)
    env_info = get_runtime_env_info(cfg)
    unicore_info = load_unicore_build_info(cfg)
    summary = build_stage_summary(cfg, spec, state, eval_metrics, env_info, unicore_info)

    summary_path = stage_out / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[STAGE {args.stage} COMPLETE] Summary written to: {summary_path}")

    if args.sync_to_submission:
        sync_deliverables_to_submission(cfg, spec)


if __name__ == "__main__":
    main()
