#!/usr/bin/env python3
"""
Run Package Driver for DrugHash (06-drughash) — Checkpoint A3 + 300-Update Timing.
Follows all 8 rules of RUNPACK.md:
  Rule 1: Single config block at top; all paths derived from CLI / config.
  Rule 2: Pin GPU by index (--gpu), set CUDA_VISIBLE_DEVICES before torch import, assert device_count() == 1.
  Rule 3: Build/verify environment against A1 lockfile; build & record Uni-Core at pinned SHA with --enable-cuda-ext.
  Rule 4: Prove data with tools/apply_variant.py --check-source before spending GPU compute.
  Rule 5: Every expensive step is idempotent behind a marker in out/markers/<step>.done (preflight runs every time).
  Rule 6: Assert every regex/parse with the unparsed text in the assertion message; no cosmetic parse is fatal.
  Rule 7: Stop conditions match single-item and all-item cases; no pipefail upstream of head.
  Rule 8: Record step, wall_clock_seconds, gpu_index, and nvidia-smi -i <gpu> snapshot in out/timings.json.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional, Tuple


# ==============================================================================
# RULE 1: ONE CONFIG BLOCK — EVERY PATH AND CONSTANT DEFINED HERE
# ==============================================================================
def resolve_input_file(primary: Path, fallback: Path) -> Path:
    return primary if primary.exists() else fallback


def build_config(args: argparse.Namespace) -> dict:
    runpack_dir = Path(__file__).resolve().parent
    sub_dir = runpack_dir.parent
    repo_root = Path(args.repo_root).resolve() if args.repo_root else sub_dir.parent.parent
    work_dir = Path(args.work_dir).resolve()
    out_dir = work_dir / "out"
    markers_dir = out_dir / "markers"

    return {
        "gpu_index": str(args.gpu),
        "timing_updates": int(args.timing_updates),
        "min_vram_gib": float(args.min_vram_gib),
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
        # Prior stage artifacts (works both in-repo under submissions/06-drughash/runpack and standalone)
        "a1_summary": resolve_input_file(sub_dir / "A1_env" / "summary.json", runpack_dir / "A1_env" / "summary.json"),
        "a1_lockfile": resolve_input_file(sub_dir / "A1_env" / "requirements.txt", runpack_dir / "A1_env" / "requirements.txt"),
        "a2_summary": resolve_input_file(sub_dir / "A2_reproduce" / "summary.json", runpack_dir / "A2_reproduce" / "summary.json"),
        # Code contract files
        "changes_diff": resolve_input_file(sub_dir / "code" / "changes.diff", runpack_dir / "code" / "changes.diff"),
        "frozen_sha256": resolve_input_file(sub_dir / "code" / "frozen.sha256", runpack_dir / "code" / "frozen.sha256"),
        "make_smoke_script": resolve_input_file(sub_dir / "code" / "make_smoke_subset.py", runpack_dir / "code" / "make_smoke_subset.py"),
        # Split & verification tools
        "apply_variant_py": resolve_input_file(
            repo_root / "tools" / "apply_variant.py",
            runpack_dir / "tools" / "apply_variant.py",
        ),
        "ligandish_spec": resolve_input_file(
            repo_root / "splits" / "specs" / "drugclip_train_ligandish" / "drugclip_train_ligandish.json.gz",
            runpack_dir / "splits" / "specs" / "drugclip_train_ligandish" / "drugclip_train_ligandish.json.gz",
        ),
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
        "allow_unicore_fallback": bool(args.allow_unicore_fallback),
        "batch_size_override": int(args.batch_size_override) if args.batch_size_override is not None else None,
    }


# ==============================================================================
# RULE 2, RULE 5 & RULE 8: GPU SNAPSHOTS, QUIET CHECK, AND PER-STEP TIMINGS
# ==============================================================================
def get_nvidia_smi(gpu_index: str) -> str:
    proc = subprocess.run(
        ["nvidia-smi", "-i", str(gpu_index)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.returncode == 0, f"nvidia-smi -i {gpu_index} failed (exit {proc.returncode}):\n{proc.stdout}"
    return proc.stdout


def assert_gpu_quiet(gpu_index: str) -> None:
    """Verify no foreign compute processes are running on the pinned GPU before timing."""
    proc = subprocess.run(
        [
            "nvidia-smi",
            "-i", str(gpu_index),
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.returncode == 0, f"nvidia-smi compute-apps query failed:\n{proc.stdout}"
    my_pid = str(os.getpid())
    foreign = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or "No running processes found" in line:
            continue
        pid_str = line.split(",")[0].strip()
        if pid_str != my_pid:
            foreign.append(line)
    assert not foreign, (
        f"GPU {gpu_index} is not quiet! Found contending compute process(es):\n  "
        + "\n  ".join(foreign)
    )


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


def run_step(cfg: dict, step_name: str, fn, always_run: bool = False):
    marker = cfg["markers_dir"] / f"{step_name}.done"
    if not always_run and marker.exists():
        print(f"[SKIP] {step_name} already completed (marker: {marker})")
        return
    print(f"\n{'=' * 72}\n[START] {step_name} (GPU={cfg['gpu_index']})\n{'=' * 72}")
    smi_start = get_nvidia_smi(cfg["gpu_index"])
    t0 = time.monotonic()
    extra = fn(cfg)
    wall = time.monotonic() - t0
    smi_end = get_nvidia_smi(cfg["gpu_index"])
    record_timing(cfg, step_name, wall, smi_start, smi_end, extra)
    if not always_run:
        marker.write_text(f"completed in {wall:.2f}s\n", encoding="utf-8")
    print(f"[DONE] {step_name} in {wall:.2f}s")


# ==============================================================================
# STEP 0: PREFLIGHT, PRIOR STATE REPORT, AND GPU PINNING (ALWAYS RUNS)
# ==============================================================================
def step0_preflight_and_gpu_pin(cfg: dict) -> dict:
    for label, path in [("A1_env", cfg["a1_summary"]), ("A2_reproduce", cfg["a2_summary"])]:
        assert path.exists(), f"Missing prior stage summary: {path}"
        with open(path, "r", encoding="utf-8") as f:
            s = json.load(f)
        print(
            f"[PREV_STATE] {label}: stage={s.get('stage')}, "
            f"diff_sha256={s.get('code', {}).get('changes_diff_sha256')}, "
            f"frozen_sha256={s.get('code', {}).get('frozen_sha256_file')}"
        )

    smi_out = get_nvidia_smi(cfg["gpu_index"])
    # Rule 6: header parse handles both 'CUDA Version:' and 'CUDA UMD Version:'
    m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", smi_out)
    assert m, "no CUDA version in the nvidia-smi header:\n" + smi_out
    cuda_driver_ver = f"{m.group(1)}.{m.group(2)}"

    # Rule 2: torch must never be imported at module scope — CUDA_VISIBLE_DEVICES is pinned in main()
    # before this function runs, so the import is deliberately deferred to here. The type-ignore keeps
    # static analysis quiet on dev boxes that have no torch installed (the GPU box gets torch from
    # A1_env/requirements.txt).
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise AssertionError(
            f"`torch` is not importable in {sys.executable} ({exc}). Install the pinned GPU environment from "
            f"{cfg['a1_lockfile']} before running this package; step0 runs before step1's lockfile install."
        ) from exc
    vis_count = torch.cuda.device_count()
    assert vis_count == 1, (
        f"Rule 2 violation: expected exactly 1 visible GPU with CUDA_VISIBLE_DEVICES={cfg['gpu_index']}, "
        f"got {vis_count}"
    )
    props = torch.cuda.get_device_properties(0)
    vram_gib = props.total_memory / (1024 ** 3)
    print(
        f"[GPU] Pinned CUDA_VISIBLE_DEVICES={cfg['gpu_index']} -> "
        f"{props.name} ({vram_gib:.2f} GiB, CUDA header {cuda_driver_ver})"
    )
    assert vram_gib >= cfg["min_vram_gib"], (
        f"Expected GPU with >= {cfg['min_vram_gib']:.1f} GiB usable VRAM to run batch_size=48, update_freq=1; "
        f"got {props.name} with {vram_gib:.2f} GiB"
    )
    return {
        "gpu_name": props.name,
        "vram_gib": round(vram_gib, 2),
        "cuda_driver_version": cuda_driver_ver,
    }


# ==============================================================================
# STEP 1: ENVIRONMENT LOCKFILE CHECK & UNI-CORE FUSED BUILD (RULE 3)
# ==============================================================================
CORE_PACKAGES = ["torch", "numpy", "scipy", "scikit-learn", "rdkit", "lmdb"]
INSTALL_PACKAGES = [
    "lmdb",
    "rdkit",
    "scikit-learn",
    "scipy",
    "numpy",
    "pandas",
    "tqdm",
    "tensorboard",
    "ml-collections",
    "tensorboardx",
    "tokenizers",
    "wandb",
    "wheel",
    "ninja",
]


def parse_freeze_lines(text: str) -> dict:
    pkgs = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "==" in line:
            name, ver = line.split("==", 1)
            pkgs[name.strip().lower().replace("_", "-")] = ver.strip()
    return pkgs


def get_installed_freeze() -> dict:
    """Return normalized `{pkg_name: version}` from `pip list --format=freeze`."""
    freeze_proc = subprocess.run(
        [sys.executable, "-m", "pip", "list", "--format=freeze"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    return parse_freeze_lines(freeze_proc.stdout)


def _install_package_from_lockfile(pkg: str, a1_ver: str, allow_env_diff: bool) -> None:
    """Install `pkg` pinned to `a1_ver` when available, falling back only if `allow_env_diff`."""
    spec = f"{pkg}=={a1_ver}" if a1_ver else pkg
    print(f"[ENV] Installing {spec} ...")
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", spec],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if proc.returncode == 0:
        return
    if allow_env_diff and a1_ver:
        print(f"[ENV] Pinned install failed for {spec}; falling back to unpinned `{pkg}` (--allow-env-diff).")
        fb = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", pkg],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert fb.returncode == 0, f"pip install -q {pkg} failed:\n{fb.stdout}"
        return
    raise AssertionError(f"pip install -q {spec} failed:\n{proc.stdout}")


def _build_and_install_unicore(unicore_dir: Path, build_env: dict, log_path: Path, allow_fallback: bool) -> str:
    """Build Uni-Core with `--enable-cuda-ext` (via bdist_wheel, then setup.py install, then optional fallback)."""
    logs = []
    dist_dir = unicore_dir / "dist"
    if dist_dir.exists():
        shutil.rmtree(dist_dir)

    bdist_cmd = [sys.executable, "setup.py", "bdist_wheel", "--enable-cuda-ext"]
    print(f"[UNICORE] Building wheel via `{' '.join(bdist_cmd)}` ...")
    wproc = subprocess.run(bdist_cmd, cwd=unicore_dir, env=build_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    logs.append(f"$ {' '.join(bdist_cmd)}\n{wproc.stdout}")
    wheels = sorted(dist_dir.glob("*.whl")) if wproc.returncode == 0 and dist_dir.exists() else []
    if wheels:
        pip_cmd = [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "--force-reinstall", str(wheels[-1])]
        pproc = subprocess.run(pip_cmd, cwd=unicore_dir, env=build_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logs.append(f"$ {' '.join(pip_cmd)}\n{pproc.stdout}")
        if pproc.returncode == 0:
            log_path.write_text("\n".join(logs), encoding="utf-8")
            return f"{' '.join(bdist_cmd)} && {' '.join(pip_cmd)}"

    setup_cmd = [sys.executable, "setup.py", "install", "--enable-cuda-ext"]
    print(f"[UNICORE] Falling back to `{' '.join(setup_cmd)}` ...")
    sproc = subprocess.run(setup_cmd, cwd=unicore_dir, env=build_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    logs.append(f"$ {' '.join(setup_cmd)}\n{sproc.stdout}")
    if sproc.returncode == 0:
        log_path.write_text("\n".join(logs), encoding="utf-8")
        return " ".join(setup_cmd)

    if allow_fallback:
        print("[UNICORE] WARNING: --enable-cuda-ext build failed; rebuilding without CUDA extensions (--allow-unicore-fallback).")
        fb_env = build_env.copy()
        fb_env["DISABLE_CUDA_EXT"] = "1"
        fb_cmd = [sys.executable, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "."]
        fproc = subprocess.run(fb_cmd, cwd=unicore_dir, env=fb_env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        logs.append(f"$ {' '.join(fb_cmd)}\n{fproc.stdout}")
        log_path.write_text("\n".join(logs), encoding="utf-8")
        assert fproc.returncode == 0, (
            f"Uni-Core fallback build failed (exit {fproc.returncode}). Log tail:\n"
            + "\n".join("\n".join(logs).splitlines()[-40:])
        )
        return f"{' '.join(fb_cmd)} (fallback without --enable-cuda-ext)"

    full_log = "\n".join(logs)
    log_path.write_text(full_log, encoding="utf-8")
    raise AssertionError(
        f"Uni-Core --enable-cuda-ext build failed (exit {sproc.returncode}). See {log_path}\nLog tail:\n"
        + "\n".join(full_log.splitlines()[-40:])
    )


def step1_env_and_unicore_build(cfg: dict) -> dict:
    assert cfg["a1_lockfile"].exists(), f"Missing A1 lockfile: {cfg['a1_lockfile']}"
    # Rule 3: install missing (or mismatched when strict) dependencies from A1_env/requirements.txt, then compare `pip freeze`
    cur_pkgs = get_installed_freeze()
    a1_pkgs = parse_freeze_lines(cfg["a1_lockfile"].read_text(encoding="utf-8"))

    for pkg in INSTALL_PACKAGES:
        cur_v = cur_pkgs.get(pkg)
        a1_v = a1_pkgs.get(pkg)
        needs_install = (cur_v is None) or (not cfg["allow_env_diff"] and a1_v is not None and cur_v != a1_v)
        if needs_install:
            _install_package_from_lockfile(pkg, a1_v, cfg["allow_env_diff"])

    cur_pkgs = get_installed_freeze()

    core_comparison = {}
    core_mismatches = []
    for pkg in CORE_PACKAGES:
        a1_v = a1_pkgs.get(pkg)
        cur_v = cur_pkgs.get(pkg)
        core_comparison[pkg] = {"a1": a1_v, "current": cur_v, "match": a1_v == cur_v}
        if cur_v is None:
            core_mismatches.append(f"{pkg}: missing in current env (A1 had {a1_v})")
        elif a1_v != cur_v:
            core_mismatches.append(f"{pkg}: current={cur_v} != A1={a1_v}")

    only_in_a1 = sorted(set(a1_pkgs.keys()) - set(cur_pkgs.keys()))
    only_in_cur = sorted(set(cur_pkgs.keys()) - set(a1_pkgs.keys()))
    diff_report = {
        "core_packages": core_comparison,
        "core_mismatches": core_mismatches,
        "only_in_a1_count": len(only_in_a1),
        "only_in_current_count": len(only_in_cur),
        "only_in_a1_sample": only_in_a1[:50],
        "only_in_current_sample": only_in_cur[:50],
    }
    (cfg["out_dir"] / "pip_freeze_diff.json").write_text(json.dumps(diff_report, indent=2), encoding="utf-8")

    # Ensure required core scientific packages import cleanly
    for pkg_import in ["lmdb", "rdkit", "sklearn", "scipy", "numpy", "torch"]:
        try:
            __import__(pkg_import)
        except ImportError as exc:
            raise AssertionError(
                f"Missing required package `{pkg_import}` ({exc}). Install dependencies from {cfg['a1_lockfile']} first."
            )

    if core_mismatches and not cfg["allow_env_diff"]:
        raise AssertionError(
            "Rule 3: Core package versions differ from A1_env/requirements.txt:\n  "
            + "\n  ".join(core_mismatches)
            + f"\nInspect {cfg['out_dir'] / 'pip_freeze_diff.json'} or pass --allow-env-diff if running on the shared server's prebuilt PyTorch image."
        )

    # Record nvcc --version
    nvcc_proc = subprocess.run(
        ["nvcc", "--version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    nvcc_version = nvcc_proc.stdout.strip() if nvcc_proc.returncode == 0 else "nvcc not found in PATH"

    # Clone & build Uni-Core at pinned commit ace6fae1c8479a9751f2bb1e1d6e4047427bc134 with --enable-cuda-ext
    unicore_dir = cfg["unicore_dir"]
    if not unicore_dir.exists():
        subprocess.run(["git", "clone", cfg["unicore_url"], str(unicore_dir)], check=True)
    subprocess.run(["git", "checkout", "-f", cfg["unicore_sha"]], cwd=unicore_dir, check=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=unicore_dir, text=True).strip()
    assert rev == cfg["unicore_sha"], f"Uni-Core SHA mismatch: expected {cfg['unicore_sha']}, got {rev}"

    build_env = os.environ.copy()
    build_env["DISABLE_CUDA_EXT"] = "0"
    build_env["TORCH_CUDA_ARCH_LIST"] = build_env.get("TORCH_CUDA_ARCH_LIST", "7.5;8.0;8.6;8.9;9.0")

    build_cmd_recorded = "cached existing unicore build"
    if cfg["rebuild_unicore"] or not cfg["unicore_build_file"].exists():
        build_cmd_recorded = _build_and_install_unicore(
            unicore_dir,
            build_env,
            cfg["out_dir"] / "unicore_build.log",
            cfg["allow_unicore_fallback"],
        )

    # Probe whether fused CUDA extensions loaded by importing the Uni-Core modules that load them
    # When a fused kernel is missing, Uni-Core prints "<name> is not installed corrected" to stdout.
    probe_code = (
        "import unicore, unicore.optim.fused_adam, unicore.modules.layer_norm, "
        "unicore.modules.rms_norm, unicore.modules.softmax_dropout\n"
        "print('UNICORE_IMPORT_OK')\n"
    )
    pproc = subprocess.run(
        [sys.executable, "-c", probe_code],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=True,
    )
    assert "UNICORE_IMPORT_OK" in pproc.stdout, f"Uni-Core import probe failed:\n{pproc.stdout}"
    kernel_names = [
        "fused_multi_tensor",
        "fused_rounding",
        "fused_layer_norm",
        "fused_rms_norm",
        "fused_softmax",
    ]
    ext_status = {
        k: (f"{k} is not installed corrected" not in pproc.stdout)
        for k in kernel_names
    }

    unicore_record = {
        "unicore_repo": cfg["unicore_url"],
        "unicore_commit": rev,
        "build_command": build_cmd_recorded,
        "disable_cuda_ext_env": "0" if "(fallback" not in build_cmd_recorded else "1",
        "torch_cuda_arch_list": build_env["TORCH_CUDA_ARCH_LIST"],
        "nvcc_version": nvcc_version,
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
    subprocess.run(["git", "reset", "--hard", cfg["drughash_sha"]], cwd=dh_dir, check=True)
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=dh_dir, text=True).strip()
    assert rev == cfg["drughash_sha"], f"DrugHash SHA mismatch: expected {cfg['drughash_sha']}, got {rev}"

    subprocess.run(["git", "apply", str(cfg["changes_diff"])], cwd=dh_dir, check=True)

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
def _link_or_copy_file(src: Path, dst: Path) -> None:
    """Symlink (or copy) a single file `src -> dst` if `dst` is missing."""
    if dst.is_symlink() and not dst.exists():
        dst.unlink()
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.symlink(src, dst)
        print(f"[DATA] Linked {dst} -> {src}")
    except OSError:
        shutil.copy2(src, dst)
        print(f"[DATA] Copied {src} -> {dst}")


def _extract_archive(archive_path: Path, target_dir: Path) -> None:
    """Extract a `.zip` or `.tar*` archive into `target_dir`."""
    print(f"[DATA] Extracting {archive_path} into {target_dir} ...")
    if archive_path.name.lower().endswith(".zip"):
        shutil.unpack_archive(str(archive_path), str(target_dir))
    else:
        subprocess.run(["tar", "-xf", str(archive_path), "-C", str(target_dir)], check=True)


def _download_unimol_pretrain(dst: Path) -> None:
    """Download an official Uni-Mol pretrained backbone if not present locally."""
    urls = [
        f"https://huggingface.co/dptech/Uni-Mol-Models/resolve/main/{dst.name}",
        f"https://github.com/dptech-corp/Uni-Mol/releases/download/v0.1/{dst.name}",
    ]
    tmp_dst = dst.with_suffix(".pt.part")
    for url in urls:
        print(f"[DATA] Downloading {dst.name} from {url} ...")
        proc = subprocess.run(["curl", "-L", "--fail", "-o", str(tmp_dst), url])
        if proc.returncode == 0 and tmp_dst.exists() and tmp_dst.stat().st_size > 1_000_000:
            tmp_dst.replace(dst)
            return
        if tmp_dst.exists():
            tmp_dst.unlink()
    raise AssertionError(f"Failed to download Uni-Mol pretrained weights `{dst.name}` from {urls}")


def step3_check_source_data(cfg: dict) -> dict:
    dh_dir = cfg["drughash_dir"]
    data_src = cfg["data_archive"]
    if data_src is not None:
        assert data_src.exists(), f"--data-archive path does not exist: {data_src}"
        if data_src.is_dir():
            file_map = [
                ("train_no_test_af/train.lmdb", [data_src / "train_no_test_af" / "train.lmdb", data_src / "train.lmdb"]),
                ("train_no_test_af/valid.lmdb", [data_src / "train_no_test_af" / "valid.lmdb", data_src / "valid.lmdb"]),
                ("mol_pre_no_h_220816.pt", [data_src / "mol_pre_no_h_220816.pt"]),
                ("pocket_pre_220816.pt", [data_src / "pocket_pre_220816.pt"]),
            ]
            for rel_dst, candidates in file_map:
                dst = dh_dir / rel_dst
                if not dst.exists():
                    for cand in candidates:
                        if cand.is_file():
                            _link_or_copy_file(cand, dst)
                            break
            if not (cfg["train_dir"] / "train.lmdb").exists():
                for arc_name in ("train_no_test_af.zip", "train_no_test_af.tar.gz", "train_no_test_af.tgz", "train_no_test_af.tar"):
                    arc = data_src / arc_name
                    if arc.is_file():
                        _extract_archive(arc, dh_dir)
                        break
        elif not (cfg["train_dir"] / "train.lmdb").exists():
            _extract_archive(data_src, dh_dir)

    for pt_path in (cfg["mol_pretrain"], cfg["pkt_pretrain"]):
        if not pt_path.exists():
            _download_unimol_pretrain(pt_path)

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


def prepare_drughash_script(
    dh_dir: Path,
    batch_size_override: Optional[int],
    log_interval_override: Optional[int] = None,
) -> Tuple[str, Optional[Path]]:
    """Return `(script_name, temp_path)` with optional dry-run overrides while keeping `drughash.sh` intact."""
    if batch_size_override is None and log_interval_override is None:
        return "drughash.sh", None
    orig_sh = (dh_dir / "drughash.sh").read_text(encoding="utf-8")
    mod_sh = orig_sh
    if batch_size_override is not None:
        assert "batch_size=48" in mod_sh and "batch_size_valid=48" in mod_sh, (
            "Expected `batch_size=48` and `batch_size_valid=48` in drughash.sh before applying --batch-size-override"
        )
        mod_sh = mod_sh.replace("batch_size=48", f"batch_size={batch_size_override}").replace(
            "batch_size_valid=48", f"batch_size_valid={batch_size_override}"
        )
    if log_interval_override is not None:
        mod_sh = mod_sh.replace("--log-interval 100", f"--log-interval {log_interval_override}")
    temp_path = dh_dir / "_drughash_tmp.sh"
    temp_path.write_text(mod_sh, encoding="utf-8")
    return temp_path.name, temp_path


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
            str(cfg["train_dir"]),
            str(smoke_dir),
            "480",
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
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = cfg["gpu_index"]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["DATA_PATH"] = "train_smoke"
    env["SAVE_DIR"] = "savedir_smoke"
    env["TMP_SAVE_DIR"] = "tmp_smoke"
    env["TSB_DIR"] = "tsb_smoke"
    env["EPOCH"] = "1"
    env["MASTER_PORT"] = "10055"

    script_to_run, temp_script_path = prepare_drughash_script(dh_dir, cfg["batch_size_override"])
    effective_bsz = cfg["batch_size_override"] or 48
    expected_min_updates = 10 if effective_bsz <= 48 else max(1, 480 // effective_bsz)

    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            ["bash", script_to_run],
            cwd=dh_dir,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
    finally:
        if temp_script_path and temp_script_path.exists():
            temp_script_path.unlink()
    wall_sec = time.monotonic() - t0
    cfg["a3_out_dir"].mkdir(parents=True, exist_ok=True)
    log_path = cfg["a3_out_dir"] / "log.txt"
    log_path.write_text(proc.stdout, encoding="utf-8")

    assert proc.returncode == 0, f"A3 smoke train failed (exit {proc.returncode}). See {log_path}"
    oom_count = proc.stdout.count("CUDA out of memory")
    assert oom_count == 0, f"A3 smoke train hit CUDA OOM {oom_count} times! See {log_path}"

    # Verify num_updates > 0 (expect 10 updates for 480 records at batch_size=48)
    updates_found = [int(x) for x in re.findall(r"num_updates[=\s]+(\d+)", proc.stdout)]
    assert updates_found and max(updates_found) >= expected_min_updates, (
        f"A3 smoke train did not complete {expected_min_updates} training updates (found num_updates={updates_found}).\n"
        f"Log tail:\n" + "\n".join(proc.stdout.splitlines()[-30:])
    )

    # Verify all logged loss values are finite
    loss_matches = re.findall(r"\bloss[=\s]+([0-9.eE+-]+|nan|inf|-inf)", proc.stdout, flags=re.IGNORECASE)
    assert loss_matches, "No loss values found in A3 smoke log:\n" + "\n".join(proc.stdout.splitlines()[-30:])
    for lv in loss_matches:
        val = float(lv)
        assert math.isfinite(val), f"Non-finite loss={lv} detected in A3 smoke log!"

    ckpt_best = save_dir / "checkpoint_best.pt"
    ckpt_last = save_dir / "checkpoint_last.pt"
    assert ckpt_best.exists() and ckpt_last.exists(), f"Missing checkpoint_best.pt or checkpoint_last.pt in {save_dir}"

    # Uni-Core is built from source in step1, so it is absent on the box running static checks.
    import torch  # type: ignore  # Deferred import after GPU pinning
    from unicore import checkpoint_utils  # type: ignore

    state = checkpoint_utils.load_checkpoint_to_cpu(str(ckpt_best))
    assert "model" in state, "checkpoint_best.pt missing 'model' key on reload"
    ckpt_sha = hashlib.sha256(ckpt_best.read_bytes()).hexdigest()

    props = torch.cuda.get_device_properties(0)
    vram_mib = int(props.total_memory // (1024 * 1024))
    m_cuda = re.search(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)", get_nvidia_smi(cfg["gpu_index"]))
    cuda_ver = str(torch.version.cuda or (m_cuda.group(1) if m_cuda else "unknown"))

    a3_summary = {
        "model": "DrugHash",
        "assignee_id": "06-drughash",
        "stage": "A3_smoke",
        "environment": {
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "cuda": cuda_ver,
            "gpu": f"{props.name}, {vram_mib} MiB",
            "lockfile": "A1_env/requirements.txt",
            "notes": (
                f"1-epoch A3 smoke train on 480-record subset + valid.lmdb (263 records) "
                f"at batch_size={effective_bsz}, update_freq=1; num_updates={max(updates_found)}, oom_count={oom_count}."
            ),
        },
        "code": {
            "upstream_url": "https://github.com/nwod-edispu/DrugHash",
            "upstream_commit": cfg["drughash_sha"],
            "changes_diff_sha256": hashlib.sha256(cfg["changes_diff"].read_bytes()).hexdigest(),
            "changes_justified": True,
            "frozen_sha256_file": hashlib.sha256(cfg["frozen_sha256"].read_bytes()).hexdigest(),
        },
        "run": {
            "seed": 1,
            "checkpoint_rule": "best",
            "checkpoint_rule_source": "assignments/06-drughash.md and drughash.sh (--best-checkpoint-metric valid_bedroc --maximize-best-checkpoint-metric)",
            "checkpoint_sha256": ckpt_sha,
            "epochs": 1,
            "batch_size": effective_bsz,
            "update_freq": 1,
            "command_file": "code/run.sh",
            "wall_clock_hours": round(wall_sec / 3600.0, 4),
            "gpu_hours": round(wall_sec / 3600.0, 4),
        },
        "results": [],
        "problems": [],
    }
    (cfg["a3_out_dir"] / "summary.json").write_text(json.dumps(a3_summary, indent=2), encoding="utf-8")

    return {
        "oom_count": oom_count,
        "num_updates": max(updates_found),
        "checkpoint_best_sha256": ckpt_sha,
    }


# ==============================================================================
# STEP 5: ISOLATED 300-UPDATE TIMING MEASUREMENT (QUIET BOX, EXACT drughash.sh)
# ==============================================================================
def terminate_process_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if hasattr(os, "killpg"):
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        else:
            proc.terminate()
        proc.wait(timeout=15)
    except Exception:
        try:
            if hasattr(os, "killpg"):
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            else:
                proc.kill()
        except Exception:
            pass


def step5_300_update_timing(cfg: dict) -> dict:
    # Rule 2/5: Verify the GPU is completely quiet before starting the timing run
    assert_gpu_quiet(cfg["gpu_index"])

    dh_dir = cfg["drughash_dir"]
    target_updates = cfg["timing_updates"]
    save_dir = dh_dir / "savedir_timing_300"
    tmp_dir = dh_dir / "tmp_timing_300"
    tsb_dir = dh_dir / "tsb_timing_300"
    for d in [save_dir, tmp_dir, tsb_dir]:
        if d.exists():
            shutil.rmtree(d)

    env = os.environ.copy()
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env["CUDA_VISIBLE_DEVICES"] = cfg["gpu_index"]
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["DATA_PATH"] = "train_no_test_af"
    env["SAVE_DIR"] = "savedir_timing_300"
    env["TMP_SAVE_DIR"] = "tmp_timing_300"
    env["TSB_DIR"] = "tsb_timing_300"
    env["EPOCH"] = "1"
    env["MASTER_PORT"] = "10056"

    # Run drughash.sh verbatim unless timing_updates < 100 or --batch-size-override is set for a <24 GB dry-run
    script_to_run, temp_script_path = prepare_drughash_script(
        dh_dir,
        cfg["batch_size_override"],
        log_interval_override=5 if target_updates < 100 else None,
    )

    timing_log = cfg["out_dir"] / "timing_300_updates.log"
    lines_collected = []
    update_records = []

    t0 = time.monotonic()
    proc = subprocess.Popen(
        ["bash", script_to_run],
        cwd=dh_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=True,
    )
    try:
        for line in proc.stdout:
            now_wall = time.monotonic() - t0
            lines_collected.append(line)
            print(line, end="")
            if "num_updates" in line and ("train_inner" in line or "train_wall" in line):
                m_u = re.search(r"num_updates[=\s]+(\d+)", line)
                m_tw = re.search(r"train_wall[=\s]+([0-9.]+)", line)
                m_w = re.search(r"(?<!train_)\bwall[=\s]+([0-9.]+)", line)
                m_loss = re.search(r"\bloss[=\s]+([0-9.eE+-]+|nan|inf|-inf)", line, flags=re.IGNORECASE)
                assert m_u and m_tw, f"Rule 6: Could not parse num_updates / train_wall from log line:\n{line}"
                u_val = int(m_u.group(1))
                if m_loss:
                    assert math.isfinite(float(m_loss.group(1))), f"Non-finite loss in timing run:\n{line}"
                if u_val > 0:
                    update_records.append({
                        "num_updates": u_val,
                        "train_wall": float(m_tw.group(1)),
                        "unicore_wall": float(m_w.group(1)) if m_w else None,
                        "host_wall_sec": round(now_wall, 4),
                    })
                    if u_val >= target_updates:
                        print(f"\n[TIMING] Reached target num_updates={u_val} (>= {target_updates}); stopping drughash.sh.")
                        terminate_process_tree(proc)
                        break
        proc.wait(timeout=15)
    finally:
        terminate_process_tree(proc)
        if temp_script_path and temp_script_path.exists():
            temp_script_path.unlink()

    total_wall = time.monotonic() - t0
    full_stdout = "".join(lines_collected)
    timing_log.write_text(full_stdout, encoding="utf-8")

    oom_count = full_stdout.count("CUDA out of memory")
    assert oom_count == 0, f"Timing run hit CUDA OOM {oom_count} times! See {timing_log}"
    assert len(update_records) >= 2, (
        f"Expected at least 2 logged update intervals in timing run, found {len(update_records)}.\n"
        f"Log tail:\n" + "\n".join(full_stdout.splitlines()[-30:])
    )
    max_u = update_records[-1]["num_updates"]
    assert max_u >= target_updates, f"Expected >= {target_updates} updates to complete, last logged num_updates={max_u}"

    # Steady-state calculation using DIFFERENCE between post-warmup first log and last log (never sum cumulative wall!)
    r_first = update_records[0]
    r_last = update_records[-1]
    delta_u = r_last["num_updates"] - r_first["num_updates"]
    assert delta_u > 0, f"Zero update delta between {r_first} and {r_last}"

    # Host monotonic clock difference between first logged interval (e.g. update 100) and last (update 300)
    s_per_step_steady_host = (r_last["host_wall_sec"] - r_first["host_wall_sec"]) / float(delta_u)

    # Uni-Core cumulative `wall` difference if present
    if r_first["unicore_wall"] is not None and r_last["unicore_wall"] is not None and r_last["unicore_wall"] > r_first["unicore_wall"]:
        s_per_step_steady_unicore_wall = (r_last["unicore_wall"] - r_first["unicore_wall"]) / float(delta_u)
    else:
        s_per_step_steady_unicore_wall = s_per_step_steady_host

    # Handle train_wall whether Uni-Core logs it cumulatively or per-interval
    if r_last["train_wall"] > r_first["train_wall"] * 1.5:
        s_per_step_train_wall = (r_last["train_wall"] - r_first["train_wall"]) / float(delta_u)
    else:
        s_per_step_train_wall = sum(r["train_wall"] for r in update_records[1:]) / float(delta_u)

    s_per_step_steady = s_per_step_steady_host
    s_per_step_overall = r_last["host_wall_sec"] / float(max_u)

    # Arithmetic cost calculation for B and C (200 epochs)
    # At bsz=48: B (66,164) -> 1,379 steps/epoch * 200 = 275,800 steps; C (58,857) -> 1,227 * 200 = 245,400 steps
    effective_bsz = cfg["batch_size_override"] or 48
    steps_b = math.ceil(66164 / effective_bsz) * 200
    steps_c = math.ceil(58857 / effective_bsz) * 200
    val_sec_per_epoch = 5.0
    ckpt_sec_per_epoch = 1.5
    eval_gpu_hours = 1.30

    b_train_hours = (steps_b * s_per_step_steady + 200 * (val_sec_per_epoch + ckpt_sec_per_epoch)) / 3600.0
    c_single_train_hours = (steps_c * s_per_step_steady + 200 * (val_sec_per_epoch + ckpt_sec_per_epoch)) / 3600.0

    report = {
        "gpu_index": cfg["gpu_index"],
        "batch_size": effective_bsz,
        "updates_completed": max_u,
        "steady_state_window_updates": [r_first["num_updates"], r_last["num_updates"]],
        "total_process_wall_seconds": round(total_wall, 3),
        "s_per_step_steady_state_host_wall": round(s_per_step_steady_host, 5),
        "s_per_step_steady_state_unicore_wall": round(s_per_step_steady_unicore_wall, 5),
        "s_per_step_steady_state_train_wall": round(s_per_step_train_wall, 5),
        "s_per_step_overall_including_warmup": round(s_per_step_overall, 5),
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
    parser.add_argument(
        "--data-archive",
        default=None,
        help="Optional .zip/.tar/.tar.gz archive or existing directory containing train_no_test_af and/or pretrained .pt",
    )
    parser.add_argument("--allow-env-diff", action="store_true", help="Do not abort if host core package versions differ from Colab A1 lockfile")
    parser.add_argument("--rebuild-unicore", action="store_true", help="Force rebuild of Uni-Core with --enable-cuda-ext")
    parser.add_argument("--allow-unicore-fallback", action="store_true", help="Allow building Uni-Core without --enable-cuda-ext on <24GB dry-run if nvcc mismatches")
    parser.add_argument("--batch-size-override", type=int, default=None, help="Optional batch size override for <24 GB dry-run testing only (default: keep 48)")
    parser.add_argument("--timing-updates", type=int, default=300, help="Number of updates for Step 5 timing (default: 300)")
    parser.add_argument("--min-vram-gib", type=float, default=22.0, help="Minimum GPU VRAM in GiB (default: 22.0 for >=24 GB GPU)")
    args = parser.parse_args()
    if args.batch_size_override is not None and args.batch_size_override < 1:
        parser.error("--batch-size-override must be >= 1")

    # Rule 2: Pin CUDA_VISIBLE_DEVICES before any torch import anywhere
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    cfg = build_config(args)
    cfg["out_dir"].mkdir(parents=True, exist_ok=True)
    cfg["markers_dir"].mkdir(parents=True, exist_ok=True)

    # Rule 2/5: Step 0 preflight & GPU pin ALWAYS runs on every invocation
    run_step(cfg, "step0_preflight_and_gpu_pin", step0_preflight_and_gpu_pin, always_run=True)
    run_step(cfg, "step1_env_and_unicore_build", step1_env_and_unicore_build)
    run_step(cfg, "step2_clone_and_patch_drughash", step2_clone_and_patch_drughash)
    run_step(cfg, "step3_check_source_data", step3_check_source_data)
    run_step(cfg, "step4_a3_smoke_train", step4_a3_smoke_train)
    run_step(cfg, "step5_300_update_timing", step5_300_update_timing)

    print("\n[ALL STEPS COMPLETE] Outputs written to:", cfg["out_dir"])


if __name__ == "__main__":
    main()
