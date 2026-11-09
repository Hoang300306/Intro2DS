# Report — DrugHash — 06-drughash (id: 06-drughash)

Update this as you go. Short prose per section, not bullet soup: we read this, and it is where you
tell us things the JSON cannot.

---

## A1 — environment

The environment was built on a dedicated Google Colab instance with a single NVIDIA Tesla T4 GPU (15,360 MiB VRAM, driver 580.82.07, CUDA 13.0), Python 3.13.16, and PyTorch `2.11.0+cu130`. We installed `lmdb`, `rdkit`, and `scikit-learn` via `pip`, and cloned `Uni-Core` from `https://github.com/dptech-corp/Uni-Core` (`main` branch HEAD on 2026-10-27, which is commit `ace6fae1c8479a9751f2bb1e1d6e4047427bc134` as upstream has had no commits since 2024-06-11). On Colab T4, `Uni-Core` was installed via `pip install --no-build-isolation .` **without `--enable-cuda-ext`**, so Stage A2 was scored using standard PyTorch fallback kernels (`fused_multi_tensor`, `fused_rounding`, `fused_layer_norm`, `fused_rms_norm`, and `fused_softmax` log `is not installed corrected` in `A1_env/import_test.txt`). For the $\ge 24\text{ GB}$ machine (A3 smoke, 300-update timing, Checkpoint B, and both Checkpoint C arms), `Uni-Core` is explicitly checked out at commit `ace6fae1c8479a9751f2bb1e1d6e4047427bc134` and built with `--enable-cuda-ext` (`python setup.py install --enable-cuda-ext`) so that B and both C arms share the exact same fused-kernel build.

Before running any evaluation, we verified the released training set (`train_no_test_af/train.lmdb`, obtained from the DrugCLIP data release referenced in the DrugHash README) with `python tools/apply_variant.py --check-source splits/specs/drugclip_train_ligandish/drugclip_train_ligandish.json.gz train_no_test_af/train.lmdb`. It passed with `66,164` records and content digest `a6241dbbed25dacdc8952b4aa4d2b221f996420f4a218a1d29b90b50a0c09d08`, matching `splits/MANIFEST.json`. Following the Issue #6 review, we removed the temporary `pocket_bsz = min(bsz, 4)` cap from `unimol/tasks/drughash.py` and regenerated `code/changes.diff` (`e48edfc1741b04187fbe129222c341d6f46bf44a3143ed22f81050e69f0bcc72` $\to$ `8c6f12137d1d4fc6e16208aa6b355c6ff7313eb159f8367e1de41ea1d1d41458`) and `code/frozen.sha256` (`b8320144d01a36b88f44a405368f70733192d3e5715cfb6c24f1d45970b7e60f` $\to$ `39a50bb086c1e53a9b9146efe402a5c154c493da7daa017f69bf7727f8ad581e`) prior to Checkpoint A merge.

## A2 — reproducing the published numbers

We scored the released DrugHash checkpoint `savedir_drughash/checkpoint_best.pt` (`sha256: eb36175216da2148d47deaf56a5b6bd13daef592f21b9dfb7327b4e1e24d7047`) on both **DUD-E** (102 targets, `22,800` actives across `1,433,536` total molecules) and the processed **LIT-PCBA** LMDB benchmark (`15` targets, **`10,029` actives** across `2,807,612` total molecules, where labels are read directly from each record's integer `target` field in `mols.lmdb`). All 6 metric columns (`auroc`, `bedroc`, `ef_0.005`, `ef_0.01`, `ef_0.02`, `ef_0.05`) are computed by `cal_metrics` in `unimol/tasks/drughash.py`, with BEDROC computed at **`bedroc_alpha = 80.5`** (`CalcBEDROC(scores, 1, 80.5)` at line 100). Total actual compute spent across Checkpoint A was **`~2.40` GPU-hours** (`1.04` h for A2 Run 1, `1.30` h for A2 Run 2 at uncapped `bsz = 64`, `0.02` h for pocket-hash verification, and `0.022` h across the two A3 smoke runs).

Comparison against the published tables in **AAAI 2025, 39(16):17041–17049 (arXiv:2407.19790)**:

| Benchmark | Metric | Published (Paper) | Run 1 (`pocket_bsz=min(bsz,4)`) | Run 2 (`per_target_*.csv`, uncapped `bsz=64`) | Run 2 Relative Gap (%) | Gate |
|---|---|---:|---:|---:|---:|---|
| **DUD-E** (102 targets, Table 1) | **BEDROC** ($\alpha=80.5$) | `0.5716` (`57.16`) | `0.583648` (`+2.11%`) | `0.583589` | **`+2.10%`** | **`true` (PASS)** |
| DUD-E (102 targets, Table 1) | AUROC | `0.8373` (`83.73%`) | `0.848615` (`+1.35%`) | `0.848511` | `+1.34%` | — |
| DUD-E (102 targets, Table 1) | EF@0.5% (`ef_0.005`) | `43.03` | `43.482360` (`+1.05%`) | `43.451519` | `+0.98%` | — |
| DUD-E (102 targets, Table 1) | EF@1% (`ef_0.01`) | `37.18` | `37.890065` (`+1.91%`) | `37.858017` | `+1.82%` | — |
| DUD-E (102 targets, Table 1) | EF@2% (`ef_0.02`) | *(not in Table 1)* | `25.992540` | `25.980182` | — | — |
| DUD-E (102 targets, Table 1) | EF@5% (`ef_0.05`) | `12.07` | `12.197230` (`+1.05%`) | `12.222402` | `+1.26%` | — |
| **LIT-PCBA** (15 targets, Table 2) | **BEDROC** ($\alpha=80.5$) | `0.0714` (`7.14`) | `0.071433` (`+0.05%`) | `0.071553` | **`+0.21%`** | `false` |
| LIT-PCBA (15 targets, Table 2) | AUROC | `0.5458` (`54.58%`) | `0.549615` (`+0.70%`) | `0.549743` | `+0.72%` | — |
| LIT-PCBA (15 targets, Table 2) | EF@0.5% (`ef_0.005`) | `9.65` | `8.154618` (`-15.50%`) | `8.635399` | **`-10.51%`** | — |
| LIT-PCBA (15 targets, Table 2) | EF@1% (`ef_0.01`) | `6.14` | `6.212495` (`+1.18%`) | `6.390807` | `+4.08%` | — |
| LIT-PCBA (15 targets, Table 2) | EF@2% (`ef_0.02`) | *(not in Table 2)* | `4.141255` | `4.182015` | — | — |
| LIT-PCBA (15 targets, Table 2) | EF@5% (`ef_0.05`) | `2.42` | `2.331160` (`-3.67%`) | `2.299540` | `-4.98%` | — |

On DUD-E, every reported metric reproduces within `+0.98%` to `+2.10%` of Table 1 (`BEDROC = 0.583589` vs `0.5716`, `+2.10%`, passing the 10% gate). On LIT-PCBA, `BEDROC` (`0.071553` vs `0.0714`, `+0.21%`), `AUROC` (`0.549743` vs `0.5458`, `+0.72%`), `EF@1%` (`6.390807` vs `6.14`, `+4.08%`), and `EF@5%` (`2.299540` vs `2.42`, `-4.98%`) all match Table 2 closely; however, **LIT-PCBA `EF@0.5%` (`ef_0.005`) is the one metric that deviates substantially from the published `9.65`, reproducing at `8.154618` (`-15.50%` relative gap) in Run 1 and `8.635399` (`-10.51%` relative gap) in Run 2** (notably, `test_pcba` in Run 1 also logs `re_0.005 mean = 9.095279`, which is `-5.75%` from `9.65`).

**Pocket counts and removal of the `min(bsz, 4)` pocket batch cap** (`A2_reproduce/pocket_counts.json` and `A2_reproduce/log_pocket_hash_bsz4_vs_bsz64.txt`):
- **DUD-E (102 targets)**: `min = 1`, **`max = 1`** pocket per target (`0` targets exceed 4 pockets), and `test_dude_target` never had a pocket cap.
- **LIT-PCBA (15 targets)**: `min = 1`, **`max = 15`** pockets per target: 4 targets have $\le 4$ pockets (`FEN1: 1`, `OPRK1: 1`, `VDR: 2`, `KAT2A: 3`) and 11 targets have $6\text{–}15$ pockets (`GBA: 6`, `TP53: 6`, `ADRB2: 8`, `ALDH1: 8`, `PKM2: 9`, `MTORC1: 11`, `IDH1: 14`, `ESR1_ago: 15`, `ESR1_ant: 15`, `MAPK1: 15`, `PPARG: 15`).
- Direct comparison of the 128-bit binary pocket hashes (`torch.sign(pocket_emb)`) at `pocket_bsz = 4` vs `pocket_bsz = 64` across all 15 LIT-PCBA targets showed **0 differing bits on 13/15 targets**, **1/768 differing bits on `GBA`** (6 pockets), and **2/1408 differing bits on `MTORC1`** (11 pockets) due to fp16 batch-padding differences. Re-scoring `GBA` and `MTORC1` with `pocket_bsz = 64` against fixed molecule embeddings moved `GBA` (`auroc` `0.493533` $\to$ `0.471465`, `bedroc` `0.021148` $\to$ `0.024532`, `ef_0.005` unchanged at `2.408313`) and `MTORC1` (`auroc` `0.458137` $\to$ `0.471215`, `bedroc` `0.015411` $\to$ `0.017401`, `ef_0.005` unchanged at `0.0`). Because `@torch.no_grad()` and per-target `empty_cache()` allow all 15 targets to run at the unmodified upstream `bsz = 64` on T4, we removed `min(bsz, 4)` from `code/changes.diff`.

**Run-to-run evaluation variance**: Comparing Run 1 and Run 2 reveals non-zero run-to-run variance when scoring the exact same checkpoint (`savedir_drughash/checkpoint_best.pt`) even where the pocket batch cap never applied or was a no-op:
- On **DUD-E** (1 pocket per target), macro `BEDROC` shifted from `0.583648` to `0.583589`, macro `AUROC` from `0.848615` to `0.848511`, and individual targets shifted noticeably in early enrichment (e.g., `dpp4 EF@0.5%` moved from `62.077807` to `65.443423`).
- On **LIT-PCBA targets with $\le 4$ pockets** (where `min(bsz, 4)` is a no-op) and targets whose pocket hashes were bit-identical between `bsz = 4` and `bsz = 64`, scores also shifted between Run 1 and Run 2: `OPRK1` (1 pocket) `AUROC` `0.630811` $\to$ `0.633566`, `FEN1` (1 pocket) `BEDROC` `0.088861` $\to$ `0.089419` and `EF@1%` `8.942536` $\to$ `9.213522`, `VDR` (2 pockets) `EF@1%` `1.473604` $\to$ `1.586958`, `KAT2A` (3 pockets) `AUROC` `0.440190` $\to$ `0.440770`, `ALDH1` (8 pockets, 0 differing pocket bits) `EF@0.5%` `0.809244` $\to$ `0.837149`, and `PPARG` (15 pockets, 0 differing pocket bits) `EF@0.5%` `50.286694` $\to$ `57.470508`.
- Consequently, the jump in LIT-PCBA macro `EF@0.5%` from `-15.50%` (`8.154618`) to `-10.51%` (`8.635399`) is driven by this run-to-run evaluation noise (predominantly `PPARG`'s `+7.18` shift divided across 15 targets) rather than by removing the pocket batch cap. A plausible **hypothesis** is that `unimol/test.py` never seeds PyTorch/CUDA RNGs (`args.seed` is only passed to `CroppingPocketDataset`) and DrugHash binarizes all embeddings via `torch.sign` to $\{-1, +1\}^{128}$, producing discrete integer inner products with massive ties at the top `0.5%` cutoff when small fp16 molecule-encoding fluctuations flip a single hash bit; however, we have not isolated the exact source of the molecule-side variance, so its root cause remains open.

## A3 — smoke train, and what the real runs will cost

We created a 480-record subset (`10` batches at global `batch_size=48`) in `train_smoke/train.lmdb` using `code/make_smoke_subset.py` alongside the full `valid.lmdb` (`263` complexes) and ran `drughash.sh` for 1 epoch (`EPOCH=1`) on the Tesla T4 (`14.56 GiB`), both with the default CUDA caching allocator (Run 1 in `A3_smoke/log.txt`, `~38 s`, `0.011` h) and with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` (Run 2 in `A3_smoke/log.txt` and `A3_smoke/log_expandable_segments.txt`, `~38 s`, `0.011` h).

- **0 training updates (`num_updates = 0`) on Tesla T4 — awaiting $\ge 24\text{ GB}$ GPU after 15 November**:
  - Note on `recycling`: `drughash.sh` defines `recycling=3` at line 31 as a shell variable, **but never passes `--recycling` on the `unicore-train` command line**, so `unicore-train` runs with its default **`recycling=1`** (confirmed by `Namespace(..., recycling=1, ...)` in `A3_smoke/log.txt`).
  - **Run 1 (without `expandable_segments`)**: Each 48-sample training batch required `~14.52 GiB` (`14.11 GiB` allocated + `410.00 MiB` requested), while reserved-but-unallocated fragmentation grew to `442.41–810.87 MiB`. All `10/10` training batches hit `CUDA out of memory` (`num_updates = 0`).
  - **Run 2 (with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`)**: Reserved-but-unallocated memory dropped to **`56.76–116.76 MiB`**, allowing all `10/10` batches to reach **`13.56–13.74 GiB`** of active PyTorch allocated memory (`14.20–14.43 GiB` total process memory), but all `10/10` batches still hit `CUDA out of memory` on the final **`410.00 MiB`** allocation with only **`131.81–369.81 MiB`** free (`num_updates = 0`).
  - In both runs, `unicore.trainer` caught the OOMs, ran the full validation pass on `valid.lmdb` (`bsz = 263`, `valid_auc = 0.504`, `valid_bedroc = 0.026` in `5.0 s`), saved `checkpoint1.pt`, `checkpoint_best.pt` (`sha256: 4a3d18ffff7671a9dcb6622ba52277310af99dabaf1fd394a8176295edc885a1` in Run 1; `411a9d3cc574c616c1557c5b0bb9959bc291de774af0952dce55023dc59c2386` in Run 2), and `checkpoint_last.pt` (`1.35 s`), and verified reload via `checkpoint_utils.load_checkpoint_to_cpu`. Because `num_updates = 0` on T4, the actual backward/optimizer training path is not yet verified and will be run via `submissions/06-drughash/runpack/` on the $\ge 24\text{ GB}$ machine after 15 November.
- **Stopping rule**: `drughash.sh` sets `--max-epoch 200` and `--patience 2000` (`--best-checkpoint-metric valid_bedroc --maximize-best-checkpoint-metric`). Because `patience=2000` exceeds `max-epoch=200`, early stopping never triggers and every run trains for the full **200 epochs**, selecting `checkpoint_best.pt` by maximum `valid_bedroc`.
- **Cost extrapolation (prior to the 300-update timing run on $\ge 24\text{ GB}$)**:
  - From the validation forward pass (`0.83 s` per 48-complex batch on T4) and an estimated `~1.0–1.5 s/step` forward+backward+optimizer time on a $\ge 24\text{ GB}$ GPU:
  - **Checkpoint B (`released`, 66,164 records)**: `1,379` steps/epoch $\times 200$ epochs = `275,800` steps. At `~1.0–1.5 s/step` (plus `5 s` validation and `1.4 s` checkpointing per epoch), one epoch takes `~23–35 minutes` (`0.38–0.58 GPU-hours`), giving **`~76–115 GPU-hours`**, plus **`1.30 GPU-hours`** for DUD-E and LIT-PCBA evaluation.
  - **Checkpoint C (`drugclip_train_ligandish` and `drugclip_train_ligandish_matched`, 58,857 records each)**: `1,227` steps/epoch ($89.0\%$ of Checkpoint B) $\times 200$ epochs = `245,400` steps per variant, giving **`~68–102 GPU-hours` per variant** (**`~136–204 GPU-hours` for both C arms**), or **`~212–319 GPU-hours` total for B + C**.
  - Before Checkpoint B is authorized, our run package (`submissions/06-drughash/runpack/`) will run a 1-epoch A3 smoke train (`num_updates = 10`) and an isolated **300-update timing run** (`drughash.sh` stopped after 300 updates on a quiet GPU) to replace this `212–319 GPU-hour` bracket with a single measured `s/step` figure.

## B — retrain on the released training data

Pending 300-update timing measurement on the $\ge 24\text{ GB}$ machine after 15 November and Checkpoint B authorization.

## C — retrain on the supplied variants

Pending Checkpoint B review and merge.

## Changes to upstream code

- `drughash.sh` (hunk 1, lines 1–22): Parameterize `data_path`, `save_dir`, `tmp_save_dir`, `tsb_dir`, `MASTER_PORT`, and `epoch` via environment variables with upstream defaults preserved.
- `drughash.sh` (hunk 2, lines 30–37): Parameterize `CUDA_VISIBLE_DEVICES` (default `"0"`) and lower `--num-workers` from `8` to `2` to match 2-vCPU environments without DataLoader worker warnings.
- `retrieval.sh` (hunk 1, lines 1–13): Replace hardcoded `/home/hanj/workplace/...` paths and `savedir_10_0_s1/checkpoint_best.pt` with `./data/...` paths, `savedir_drughash/checkpoint_best.pt`, `CUDA_VISIBLE_DEVICES` env default, and `--num-workers 2`.
- `test.sh` (hunk 1, lines 1–12): Replace unset `$data_path` and hardcoded `"/home/hanj/DrugHash/data"` with `"./data"`, parameterize `RESULTS_PATH`, `WEIGHT_PATH`, `TASK`, and `CUDA_VISIBLE_DEVICES`, and set `--num-workers 2`.
- `unimol/tasks/drughash.py` (hunk 1, line 1): Add `import gc` for per-target garbage collection.
- `unimol/tasks/drughash.py` (hunk 2, line 603): Decorate `test_pcba_target` with `@torch.no_grad()` so evaluation does not build an autograd graph across 64-sample batches.
- `unimol/tasks/drughash.py` (hunk 3, lines 651–652): Call `gc.collect(); torch.cuda.empty_cache()` after molecule encoding in `test_pcba_target`.
- `unimol/tasks/drughash.py` (hunk 4, lines 689–692): Print `[PER_TARGET] PCBA ...` (contract rule 3) and free per-target arrays (`del mol_reps, pocket_reps, res, labels, mol_names; gc.collect(); torch.cuda.empty_cache()`).
- `unimol/tasks/drughash.py` (hunk 5, line 751): Decorate `test_dude_target` with `@torch.no_grad()`.
- `unimol/tasks/drughash.py` (hunk 6, lines 797–798 and 842–845): Call `gc.collect(); torch.cuda.empty_cache()` after molecule encoding in `test_dude_target`, print `[PER_TARGET] DUDE ...` (contract rule 3), and free per-target arrays (`del mol_reps, pocket_reps, res; gc.collect(); torch.cuda.empty_cache()`).

## Problems

- **Missing `@torch.no_grad()` and inter-target cleanup in upstream evaluation (`unimol/tasks/drughash.py`)**: Upstream `test.py` calls `model.eval()` without `torch.no_grad()`, and `test_pcba_target` / `test_dude_target` neither disable autograd nor free intermediate tensors between targets, causing CUDA OOM on 15 GB GPUs unless `@torch.no_grad()` and per-target cache cleanup are added.
- **Hardcoded author paths in `test.sh` and `retrieval.sh` and `lib-pcba` path spelling**: `test.sh` passes an unset `$data_path` followed by `"/home/hanj/DrugHash/data"`, `retrieval.sh` points to `savedir_10_0_s1/checkpoint_best.pt` and `/home/hanj/workplace/...`, and `unimol/tasks/drughash.py` hardcodes `./data/lib-pcba/raw/lit_pcba/` (`lib-pcba` instead of `lit-pcba`).
- **Dead `recycling=3` variable in `drughash.sh`**: Line 31 of `drughash.sh` defines `recycling=3`, but `--recycling` is never passed to `unicore-train`, so training uses the default `recycling=1` (`Namespace(..., recycling=1, ...)` in `A3_smoke/log.txt`).
- **0 training updates (`num_updates = 0`) on Tesla T4 (`14.56 GiB`) at `batch_size=48`**: Even with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` reducing unallocated reserved memory to `56.76–116.76 MiB`, a 48-complex batch reaches `13.56–13.74 GiB` allocated (`14.20–14.43 GiB` process memory) and fails on a `410.00 MiB` allocation during backward (`A3_smoke/log.txt` and `A3_smoke/log_expandable_segments.txt`), so real training step verification (`num_updates > 0`) and the 300-update timing run await the $\ge 24\text{ GB}$ GPU after 15 November.
- **Run-to-run evaluation variance and truncated stdout in A2 Run 2**: Scoring the same released checkpoint twice showed slight variance even on 1-pocket DUD-E targets (`BEDROC` `0.583648` $\to$ `0.583589`, `dpp4 EF@0.5%` `62.08` $\to$ `65.44`) and $\le 4$-pocket LIT-PCBA targets (`OPRK1 AUROC` `0.630811` $\to$ `0.633566`), shifting LIT-PCBA macro `EF@0.5%` from `8.154618` (`-15.50%`) to `8.635399` (`-10.51%`). In Run 2 (uncapped `bsz=64`), only the 118 `[PER_TARGET]` lines were captured in the log (preserved in `A2_reproduce/log.txt` alongside the full 1,513-line stdout log of Run 1).
- **Regeneration of `changes.diff` and `frozen.sha256` during Checkpoint A review**: After testing `pocket_bsz = 4` vs `pocket_bsz = 64` and finding `1/768` differing pocket hash bits on `GBA` and `2/1408` on `MTORC1`, we removed `min(bsz, 4)` from `unimol/tasks/drughash.py` and regenerated `code/changes.diff` (`e48edfc...` $\to$ `8c6f121...`) and `code/frozen.sha256` (`b832014...` $\to$ `39a50bb...`).
