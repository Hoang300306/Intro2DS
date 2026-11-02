#!/usr/bin/env python3
"""
Run on Google Colab (Tesla T4) inside /content/work/DrugHash to complete the two
immediate verification items requested in the Checkpoint A review:
1. Count the exact number of pockets per target in DUD-E (102 targets) and LIT-PCBA (15 targets),
   and verify on GPU that removing `pocket_bsz = min(bsz, 4)` (i.e. using upstream `bsz = 64`)
   produces identical binary pocket hashes and identical per-target metrics on LIT-PCBA targets
   that exceed 4 pockets.
2. Test `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on the A3 10-batch smoke train
   (`batch_size=48, update_freq=1`) on Tesla T4.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import lmdb
import numpy as np


def count_lmdb_entries(lmdb_path: str) -> int:
    env = lmdb.open(
        lmdb_path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=256,
    )
    with env.begin() as txn:
        keys = list(txn.cursor().iternext(values=False))
    env.close()
    return len(keys)


def step1_pocket_counts(drughash_dir: str, out_json: str) -> dict:
    dude_pattern = os.path.join(drughash_dir, "data", "DUD-E", "raw", "all", "*", "pocket.lmdb")
    pcba_pattern = os.path.join(drughash_dir, "data", "lib-pcba", "raw", "lit_pcba", "*", "pockets.lmdb")

    dude_files = sorted(glob.glob(dude_pattern))
    pcba_files = sorted(glob.glob(pcba_pattern))
    assert len(dude_files) == 102, f"Expected 102 DUD-E targets, found {len(dude_files)} at {dude_pattern}"
    assert len(pcba_files) == 15, f"Expected 15 LIT-PCBA targets, found {len(pcba_files)} at {pcba_pattern}"

    dude_counts = {}
    for p in dude_files:
        target = os.path.basename(os.path.dirname(p))
        dude_counts[target] = count_lmdb_entries(p)

    pcba_counts = {}
    for p in pcba_files:
        target = os.path.basename(os.path.dirname(p))
        pcba_counts[target] = count_lmdb_entries(p)

    pcba_gt4 = {k: v for k, v in pcba_counts.items() if v > 4}

    summary = {
        "DUDE": {
            "n_targets": len(dude_counts),
            "min_pockets": min(dude_counts.values()),
            "max_pockets": max(dude_counts.values()),
            "targets_gt_4": {k: v for k, v in dude_counts.items() if v > 4},
        },
        "PCBA": {
            "n_targets": len(pcba_counts),
            "min_pockets": min(pcba_counts.values()),
            "max_pockets": max(pcba_counts.values()),
            "per_target_pockets": pcba_counts,
            "targets_gt_4": pcba_gt4,
        },
    }
    print("=== POCKET COUNTS SUMMARY ===")
    print(json.dumps(summary, indent=2))
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def step2_verify_uncapped_pcba(drughash_dir: str, ref_csv: str, targets_to_score: list) -> None:
    """
    Compare:
    (a) Binary pocket representations (`pocket_reps`) across ALL 15 LIT-PCBA targets at
        `pocket_bsz=4` vs `pocket_bsz=64` (takes ~2 seconds total).
    (b) Full end-to-end per-target metrics (`auroc`, `bedroc`, `ef_0.005`, `ef_0.01`, `ef_0.02`, `ef_0.05`)
        with `pocket_bsz=64` (cap removed) against `A2_reproduce/per_target_PCBA.csv`.
    """
    import torch
    import unicore
    from unicore import checkpoint_utils, options, tasks, utils

    os.chdir(drughash_dir)
    # Remove drughash_dir from sys.path and 'unimol' from sys.modules if present so unicore's import_user_module succeeds
    sys.path = [p for p in sys.path if os.path.abspath(p) != os.path.abspath(drughash_dir)]
    for k in list(sys.modules.keys()):
        if k == "unimol" or k.startswith("unimol."):
            del sys.modules[k]

    sys.argv = [
        "test.py", "./data",
        "--user-dir", "./unimol",
        "--valid-subset", "test",
        "--results-path", "./test",
        "--num-workers", "2",
        "--ddp-backend=c10d",
        "--batch-size", "8",
        "--task", "drughash",
        "--loss", "in_batch_softmax",
        "--arch", "drughash",
        "--max-pocket-atoms", "256",
        "--fp16",
        "--fp16-init-scale", "4",
        "--fp16-scale-window", "256",
        "--seed", "1",
        "--path", "savedir_drughash/checkpoint_best.pt",
    ]
    parser = options.get_validation_parser()
    options.add_model_args(parser)
    args = options.parse_args_and_arch(parser)

    utils.set_torch_seed(args.seed)
    task = tasks.setup_task(args)
    model = task.build_model(args)
    state = checkpoint_utils.load_checkpoint_to_cpu(args.path)
    model.load_state_dict(state["model"], strict=False)
    model.half()
    model.cuda()
    model.eval()
    from unimol.tasks.drughash import cal_metrics

    def encode_pockets(name: str, pocket_bsz: int) -> np.ndarray:
        data_path = f"./data/lib-pcba/raw/lit_pcba/{name}/pockets.lmdb"
        pocket_dataset = task.load_pockets_dataset(data_path)
        pocket_data = torch.utils.data.DataLoader(
            pocket_dataset, batch_size=pocket_bsz, collate_fn=pocket_dataset.collater
        )
        pocket_reps = []
        with torch.no_grad():
            for sample in pocket_data:
                sample = unicore.utils.move_to_cuda(sample)
                dist = sample["net_input"]["pocket_src_distance"]
                et = sample["net_input"]["pocket_src_edge_type"]
                st = sample["net_input"]["pocket_src_tokens"]
                pocket_padding_mask = st.eq(model.pocket_model.padding_idx)
                pocket_x = model.pocket_model.embed_tokens(st)
                n_node = dist.size(-1)
                gbf_feature = model.pocket_model.gbf(dist, et)
                gbf_result = model.pocket_model.gbf_proj(gbf_feature)
                graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
                pocket_outputs = model.pocket_model.encoder(
                    pocket_x, padding_mask=pocket_padding_mask, attn_mask=graph_attn_bias
                )
                pocket_encoder_rep = pocket_outputs[0][:, 0, :]
                pocket_emb = model.pocket_project(pocket_encoder_rep)
                pocket_emb = torch.sign(pocket_emb)
                pocket_reps.append(pocket_emb.detach().cpu().numpy())
        return np.concatenate(pocket_reps, axis=0)

    print("\n=== CHECKING BINARY POCKET HASHES (bsz=4 vs bsz=64) ACROSS ALL 15 LIT-PCBA TARGETS ===")
    pcba_dirs = sorted(glob.glob("./data/lib-pcba/raw/lit_pcba/*/pockets.lmdb"))
    for p in pcba_dirs:
        tname = os.path.basename(os.path.dirname(p))
        r4 = encode_pockets(tname, 4)
        r64 = encode_pockets(tname, 64)
        diff_bits = int(np.sum(r4 != r64))
        total_bits = int(r4.size)
        print(f"Target {tname:10s}: shape={r4.shape}, differing_hash_bits={diff_bits}/{total_bits} (exact_match={diff_bits == 0})")

    if ref_csv and os.path.exists(ref_csv) and targets_to_score:
        ref_rows = {}
        with open(ref_csv, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                ref_rows[row["target"]] = row

        # Temporarily monkey-patch min(bsz, 4) -> 64 by calling test_pcba_target after patching source in memory
        import inspect
        src = inspect.getsource(task.test_pcba_target)
        assert "pocket_bsz = min(bsz, 4)" in src, "Expected pocket_bsz = min(bsz, 4) in test_pcba_target"
        print(f"\n=== RE-SCORING TARGETS {targets_to_score} WITH pocket_bsz=64 (CAP REMOVED) ===")
        # Patch unimol/tasks/drughash.py in-memory on DrugHashTask
        from unimol.tasks.drughash import cal_metrics
        for tname in targets_to_score:
            data_path = f"./data/lib-pcba/raw/lit_pcba/{tname}/mols.lmdb"
            mol_dataset = task.load_mols_dataset(data_path, "atoms", "coordinates")
            bsz = 64
            mol_reps = []
            labels = []
            mol_data = torch.utils.data.DataLoader(
                mol_dataset, batch_size=bsz, collate_fn=mol_dataset.collater, num_workers=2
            )
            with torch.no_grad():
                for sample in mol_data:
                    sample = unicore.utils.move_to_cuda(sample)
                    dist = sample["net_input"]["mol_src_distance"]
                    et = sample["net_input"]["mol_src_edge_type"]
                    st = sample["net_input"]["mol_src_tokens"]
                    mol_padding_mask = st.eq(model.mol_model.padding_idx)
                    mol_x = model.mol_model.embed_tokens(st)
                    n_node = dist.size(-1)
                    gbf_feature = model.mol_model.gbf(dist, et)
                    gbf_result = model.mol_model.gbf_proj(gbf_feature)
                    graph_attn_bias = gbf_result.permute(0, 3, 1, 2).contiguous().view(-1, n_node, n_node)
                    mol_outputs = model.mol_model.encoder(
                        mol_x, padding_mask=mol_padding_mask, attn_mask=graph_attn_bias
                    )
                    mol_encoder_rep = mol_outputs[0][:, 0, :]
                    mol_emb = torch.sign(model.mol_project(mol_encoder_rep))
                    mol_reps.append(mol_emb.detach().cpu().numpy())
                    labels.extend(sample["target"].detach().cpu().numpy())
            mol_reps = np.concatenate(mol_reps, axis=0)
            labels = np.array(labels, dtype=np.int32)
            torch.cuda.empty_cache()

            pocket_reps_64 = encode_pockets(tname, 64)
            res = pocket_reps_64 @ mol_reps.T
            res_single = res.max(axis=0)
            auc, bedroc, ef_list, _ = cal_metrics(labels, res_single, 80.5)
            ref = ref_rows.get(tname, {})
            print(f"[UNCAPPED bsz=64] {tname}: auroc={auc} (reported={ref.get('auroc')}) "
                  f"bedroc={bedroc} (reported={ref.get('bedroc')}) "
                  f"ef_0.005={ef_list['0.005']} (reported={ref.get('ef_0.005')}) "
                  f"ef_0.01={ef_list['0.01']} (reported={ref.get('ef_0.01')}) "
                  f"ef_0.02={ef_list['0.02']} (reported={ref.get('ef_0.02')}) "
                  f"ef_0.05={ef_list['0.05']} (reported={ref.get('ef_0.05')})")


def step3_test_expandable_segments(drughash_dir: str, out_log: str) -> None:
    print("\n=== TESTING PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ON A3 SMOKE TRAIN ===")
    env = os.environ.copy()
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["DATA_PATH"] = "train_smoke"
    env["SAVE_DIR"] = "savedir_smoke_expandable"
    env["TMP_SAVE_DIR"] = "tmp_smoke_expandable"
    env["TSB_DIR"] = "tsb_smoke_expandable"
    env["EPOCH"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"

    proc = subprocess.run(
        ["bash", "drughash.sh"],
        cwd=drughash_dir,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    with open(out_log, "w", encoding="utf-8") as f:
        f.write(proc.stdout)
    oom_count = proc.stdout.count("CUDA out of memory")
    print(f"Exit code: {proc.returncode}, 'CUDA out of memory' count: {oom_count}")
    for line in proc.stdout.splitlines()[-25:]:
        print("  ", line)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drughash-dir", default="/content/work/DrugHash")
    p.add_argument("--ref-csv", default="/content/Intro2DS/submissions/06-drughash/A2_reproduce/per_target_PCBA.csv")
    p.add_argument("--targets", nargs="*", default=["PPARG", "MAPK1"])
    p.add_argument("--skip-gpu", action="store_true")
    args = p.parse_args()

    step1_pocket_counts(args.drughash_dir, os.path.join(args.drughash_dir, "pocket_counts.json"))
    if not args.skip_gpu:
        step2_verify_uncapped_pcba(args.drughash_dir, args.ref_csv, args.targets)
        step3_test_expandable_segments(args.drughash_dir, os.path.join(args.drughash_dir, "a3_expandable_segments.log"))

