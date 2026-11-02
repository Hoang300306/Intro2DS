# Checkpoint A Report — `06-drughash` (DrugHash, AAAI 2025)

## 1. Environment (`A1_env`)
- **Upstream repository**: `https://github.com/nwod-edispu/DrugHash` at commit `b6074ea444ff3208a280dc854418e0e9478dafdd`
- **Hardware / OS**: `Tesla T4, 15360 MiB (Google Colab)`, Python `3.13.16`, PyTorch `2.11.0+cu130` (CUDA `13.0`)
- **Lockfile**: `A1_env/requirements.txt` (`Uni-Core` installed from `https://github.com/dptech-corp/Uni-Core`)
- **Patch & Frozen Hashes**:
  - `code/changes.diff` SHA-256: `8c6f12137d1d4fc6e16208aa6b355c6ff7313eb159f8367e1de41ea1d1d41458`
  - `code/frozen.sha256` SHA-256: `39a50bb086c1e53a9b9146efe402a5c154c493da7daa017f69bf7727f8ad581e`
- **Source Data Verification (`apply_variant.py --check-source`)**:
  - `train_no_test_af/train.lmdb`: **66,164 records**, digest `a6241dbbed25dacdc8952b4aa4d2b221f996420f4a218a1d29b90b50a0c09d08` (matches `drugclip_train_ligandish.json.gz`).

## 2. Minimal Code Changes (`code/changes.diff`) & Pocket Count Verification
Our `code/changes.diff` contains only three categories of non-arithmetic changes:
1. **`@torch.no_grad()` on `test_pcba_target` and `test_dude_target`**: Disables autograd graph construction during evaluation (fixing an upstream DrugCLIP/DrugHash memory leak).
2. **`del ...; gc.collect(); torch.cuda.empty_cache()`**: Explicit allocator hygiene between molecule encoding, pocket encoding, and target iterations.
3. **`[PER_TARGET]` logging & configurable environment variables in shell scripts (`drughash.sh`, `test.sh`, `retrieval.sh`)**: Emits per-target metrics required by contract rule 3 and replaces hardcoded `/home/hanj/...` paths and GPU IDs.

### Pocket Counts & Removal of the `min(bsz, 4)` Cap
- **Maximum pocket counts per target (read directly from the benchmark LMDB files)**:
  - **DUD-E (102 targets)**: Every target has exactly **1 pocket** (`min = 1, max = 1`, 0 targets > 4).
  - **LIT-PCBA (15 targets)**: Targets have between **1 and 15 pockets** (`min = 1, max = 15`): `FEN1: 1`, `OPRK1: 1`, `VDR: 2`, `KAT2A: 3` (4 targets <= 4 pockets), and `GBA: 6`, `TP53: 6`, `ADRB2: 8`, `ALDH1: 8`, `PKM2: 9`, `MTORC1: 11`, `IDH1: 14`, `ESR1_ago: 15`, `ESR1_ant: 15`, `MAPK1: 15`, `PPARG: 15` (11 targets with 6–15 pockets).
- **Direct comparison of `pocket_bsz = 4` vs uncapped `pocket_bsz = 64` on Tesla T4**:
  - Comparing the 128-bit binary pocket hashes `torch.sign(pocket_emb)` across all 15 LIT-PCBA targets shows **bitwise-identical hashes (0 differing bits)** on 13/15 targets (including all 15-pocket targets `ESR1_ago`, `ESR1_ant`, `MAPK1`, `PPARG`, and 14-pocket `IDH1`).
  - On 2/15 targets (`GBA` with 6 pockets: `1/768` bits; `MTORC1` with 11 pockets: `2/1408` bits), padding all pockets in a single batch (`bsz = 64`) vs 4-pocket sub-batches (`bsz = 4`) shifts 1–2 FP16 pre-activation values sitting within 1e-4 of 0.0 across the `torch.sign` boundary.
  - Because `@torch.no_grad()` and `torch.cuda.empty_cache()` after molecule encoding reduce pocket-encoding VRAM to < 50 MiB, **all 15 LIT-PCBA targets run cleanly on the 14.56 GiB Tesla T4 with the original uncapped `batch_size = bsz` (64)**. We therefore **removed the `pocket_bsz = min(bsz, 4)` cap entirely from `code/changes.diff`** and recorded the uncapped `bsz = 64` scores in `A2_reproduce/per_target_PCBA.csv` and `A2_reproduce/summary.json`.

## 3. Stage A2 — Reproduction of Released Checkpoint (`A2_reproduce`)
- **Evaluated Checkpoint**: `savedir_drughash/checkpoint_best.pt` (SHA-256: `eb36175216da2148d47deaf56a5b6bd13daef592f21b9dfb7327b4e1e24d7047`)

| Benchmark | Targets | AUROC (Ours / Paper) | BEDROC alpha=80.5 (Ours / Paper) | BEDROC Relative Gap | EF@0.5% (Ours / Paper) | EF@1% (Ours / Paper) | EF@2% | EF@5% (Ours / Paper) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DUD-E** | 102 | `0.8485` / `0.8373` | **`0.5836`** / `0.5716` | **`+2.10%`** (Gate <= 10%: **PASS**) | `43.45` / `43.03` | `37.86` / `37.18` | `25.98` | `12.22` / `12.07` |
| **LIT-PCBA** | 15 | `0.5497` / `0.5458` | **`0.0716`** / `0.0714` | **`+0.21%`** | `8.64` / `9.65` | `6.39` / `6.14` | `4.18` | `2.30` / `2.42` |

### Explicit Note on LIT-PCBA EF@0.5% Deviation
While LIT-PCBA mean AUROC (`0.5497` vs published `0.5458`, `+0.72%`), BEDROC (`0.0716` vs published `0.0714`, `+0.21%`), EF@1% (`6.39` vs published `6.14`, `+4.08%`), and EF@5% (`2.30` vs published `2.42`, `-4.98%`) closely match Table 2 of the AAAI 2025 paper, **LIT-PCBA EF@0.5% is the one metric that deviates substantially from the published value**: our initial capped run reported **`-15.50%`** relative to the published `9.65`, and our complete 15-target uncapped (`bsz = 64`) evaluation yields **`8.64` (`8.6354`) vs published `9.65` (`-10.51%`)**. This discrepancy is concentrated at the ultra-early `0.5%` cutoff because DrugHash scores pocket–molecule pairs via discrete 128-bit Hamming similarity (`pocket_reps @ mol_reps.T` over signs), producing large tie blocks of identical integer scores. On LIT-PCBA targets with very few actives (e.g., `ADRB2` with 17 actives, `OPRK1` with 24 actives, `IDH1` with 39 actives) and zero hits in the top `0.5%` on 6 of the 15 targets, tie ordering at the `0.5%` boundary shifts `EF@0.5%` by `10–15.5%`, whereas `BEDROC` (alpha=80.5) and `EF@1%` smooth over the top `1–2%` window.

## 4. Stage A3 — Smoke Test & `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` Diagnosis (`A3_smoke`)
- **Smoke Subset**: 480 records (`10 batches` at `batch_size = 48, update_freq = 1`) from `train_no_test_af/train.lmdb` plus full `valid.lmdb`.
- **Effect of `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on Tesla T4 (`14.56 GiB`)**:
  - Without `expandable_segments:True`, PyTorch's *reserved-but-unallocated* fragmentation pool grew to **`442.41–810.87 MiB`**, causing batches 6–10 to fail at only `6,367 MiB` allocated when requesting an `818.00 MiB` contiguous block.
  - With `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, *reserved-but-unallocated* memory dropped to **`56.76–116.76 MiB`**, allowing all `10/10` batches to reach **`13.56–13.74 GiB`** of active PyTorch allocated memory.
  - However, all `10/10` batches still hit `CUDA out of memory` on the final **`410.00 MiB`** allocation when only **`131.81–369.81 MiB`** of free physical GPU memory remained.
  - `unicore.trainer` cleanly caught the OOM on all 10 batches, executed the full validation pass (`bsz = 263`, `valid_auc = 0.504`, `valid_bedroc = 0.026`), wrote `checkpoint1.pt`, `checkpoint_best.pt` (SHA-256: `411a9d3cc574c616c1557c5b0bb9959bc291de774af0952dce55023dc59c2386`), and `checkpoint_last.pt`, and verified reload via `checkpoint_utils.load_checkpoint_to_cpu`.
- **Plan for the 24 GB Queue Slot (`runpack_06_drughash`)**:
  - Following `RUNPACK.md`, we have packaged the unattended run in `runpack_06_drughash.zip` with single-GPU pinning (`Rule 2`), lockfile verification (`Rule 3`), `apply_variant.py --check-source` (`Rule 4`), full `Uni-Core` fused-kernel build recording, the 1-epoch `A3_smoke` run, and a separate 300-update timing step recorded in `out/timings.json` (`Rule 8`).
