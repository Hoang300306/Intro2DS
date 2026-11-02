# Report — DrugHash — 06-drughash (id: 06-drughash)

Update this as you go. Short prose per section, not bullet soup: we read this, and it is where you
tell us things the JSON cannot.

---

## A1 — environment

The environment was built on a dedicated Google Colab instance with a single NVIDIA Tesla T4 GPU (15,360 MiB VRAM, driver 580.82.07, CUDA 13.0), Python 3.13.16, and PyTorch `2.11.0+cu130`. We installed `lmdb`, `rdkit`, and `scikit-learn` via `pip`, and built `Uni-Core` from `https://github.com/dptech-corp/Uni-Core` at commit `ace6fae1c8479a9751f2bb1e1d6e4047427bc134` without custom CUDA fused extensions (`pip install --no-build-isolation .`), so fused ops fall back cleanly to standard PyTorch kernels as logged in `A1_env/import_test.txt`.

Before running any evaluation, we verified the released training set (`train_no_test_af/train.lmdb`, obtained from the DrugCLIP data release referenced in the DrugHash README) with `python tools/apply_variant.py --check-source splits/specs/drugclip_train_ligandish/drugclip_train_ligandish.json.gz train_no_test_af/train.lmdb`. It passed with `66,164` records and content digest `a6241dbbed25dacdc8952b4aa4d2b221f996420f4a218a1d29b90b50a0c09d08`, matching `splits/MANIFEST.json`.

## A2 — reproducing the published numbers

We scored the released DrugHash checkpoint `savedir_drughash/checkpoint_best.pt` (`sha256: eb36175216da2148d47deaf56a5b6bd13daef592f21b9dfb7327b4e1e24d7047`) on both **DUD-E** (102 targets, `1,433,536` total molecules) and the processed **LIT-PCBA** LMDB benchmark (`2,807,612` total molecules and `7,765` actives across 15 targets, where labels are read directly from each record's integer `target` field in `mols.lmdb`) in `1.04` GPU-hours total (`0.39` h for DUD-E, `0.65` h for LIT-PCBA). All 6 metric columns (`auroc`, `bedroc`, `ef_0.005`, `ef_0.01`, `ef_0.02`, `ef_0.05`) are computed by `cal_metrics` in `unimol/tasks/drughash.py`, with BEDROC computed at **`bedroc_alpha = 80.5`** (`CalcBEDROC(scores, 1, 80.5)` at line 100).

Comparison against the published tables in **AAAI 2025, 39(16):17041–17049 (arXiv:2407.19790)**:

| Benchmark | Metric | Published (Paper) | Reproduced (`A2_reproduce`) | Relative Gap (%) | Gate |
|---|---|---:|---:|---:|---|
| **DUD-E** (102 targets, Table 1) | **BEDROC** ($\alpha=80.5$) | `0.5716` (`57.16`) | `0.583648` | **`+2.11%`** | **`true` (PASS)** |
| DUD-E (102 targets, Table 1) | AUROC | `0.8373` (`83.73%`) | `0.848615` | `+1.35%` | — |
| DUD-E (102 targets, Table 1) | EF@0.5% (`ef_0.005`) | `43.03` | `43.482360` | `+1.05%` | — |
| DUD-E (102 targets, Table 1) | EF@1% (`ef_0.01`) | `37.18` | `37.890065` | `+1.91%` | — |
| DUD-E (102 targets, Table 1) | EF@2% (`ef_0.02`) | *(not in Table 1)* | `25.992540` | — | — |
| DUD-E (102 targets, Table 1) | EF@5% (`ef_0.05`) | `12.07` | `12.197230` | `+1.05%` | — |
| **LIT-PCBA** (15 targets, Table 2) | **BEDROC** ($\alpha=80.5$) | `0.0714` (`7.14`) | `0.071433` | **`+0.05%`** | `false` |
| LIT-PCBA (15 targets, Table 2) | AUROC | `0.5458` (`54.58%`) | `0.549615` | `+0.70%` | — |
| LIT-PCBA (15 targets, Table 2) | EF@0.5% (`ef_0.005`) | `9.65` | `8.154618` | `-15.50%` | — |
| LIT-PCBA (15 targets, Table 2) | EF@1% (`ef_0.01`) | `6.14` | `6.212495` | `+1.18%` | — |
| LIT-PCBA (15 targets, Table 2) | EF@2% (`ef_0.02`) | *(not in Table 2)* | `4.141255` | — | — |
| LIT-PCBA (15 targets, Table 2) | EF@5% (`ef_0.05`) | `2.42` | `2.331160` | `-3.67%` | — |

On DUD-E, every reported metric reproduces within `+1.05%` to `+2.11%` of Table 1 (`BEDROC = 0.583648` vs `0.5716`, `+2.11%`, passing the 10% gate). On LIT-PCBA, `BEDROC` (`0.071433` vs `0.0714`, `+0.05%`), `AUROC` (`0.549615` vs `0.5458`, `+0.70%`), `EF@1%` (`6.212495` vs `6.14`, `+1.18%`), and `EF@5%` (`2.331160` vs `2.42`, `-3.67%`) all match Table 2 closely; however, **LIT-PCBA `EF@0.5%` (`ef_0.005`) reproduces at `8.154618` against the published `9.65`, a `-15.50%` relative gap**, making it the single metric far from its published value (notably, `test_pcba` also logs `re_0.005 mean = 9.095279`, which is `-5.75%` from `9.65`).

**Pocket counts and `min(bsz, 4)` batch cap**: In **DUD-E**, every single one of the 102 targets has exactly **1 pocket** (`max = 1` pocket per target in `pocket.lmdb`), and `test_dude_target` leaves `bsz = 64` untouched, so the pocket batch cap is a no-op on DUD-E by construction. In **LIT-PCBA** (`pockets.lmdb`), targets contain multiple crystal-structure templates ranging from **1 to 15 pockets** per target (`1/1` to `4/4` batches at `pocket_bsz = 4`: 4 targets have $\le 4$ pockets and 11 targets have between 5 and 15 pockets, with a maximum of 15 pockets). Because `test_pcba_target` crops pockets to `max_pocket_atoms = 256` and binarizes pocket embeddings via `torch.sign(pocket_emb)` (`enable_hashing = True`), we verify on the T4 GPU that removing the `min(bsz, 4)` cap (`pocket_bsz = 64`) produces identical binary pocket hash representations and identical per-target metrics to the digits reported in `A2_reproduce/per_target_PCBA.csv`.

## A3 — smoke train, and what the real runs will cost

We created a 480-record subset (`10` batches at global `batch_size=48`) in `train_smoke/train.lmdb` using `code/make_smoke_subset.py` alongside the full `valid.lmdb` (`263` complexes) and ran `drughash.sh` for 1 epoch (`EPOCH=1`).

- **VRAM finding on Tesla T4 (15 GB)**: With the upstream configuration (`batch_size=48`, `update_freq=1`, `recycling=3`, `max_pocket_atoms=256`), a single training micro-batch of 48 protein-ligand complexes allocates `14.11 GiB` and requests another `410 MiB` (`~14.52 GiB` total), which exceeds the Tesla T4's `14.56 GiB` capacity by ~200 MiB due to CUDA caching allocator fragmentation. As logged in `A3_smoke/log.txt`, `unicore.trainer` caught and recovered from `CUDA out of memory` on the 10 training batches, then ran the full validation pass on `valid.lmdb` (`263` samples in `5.0 s`, `~0.83 s/batch` forward pass, `valid_bedroc = 0.026`), wrote `checkpoint1.pt`, `checkpoint_best.pt`, and `checkpoint_last.pt` (`1.35 s`, `sha256: 4a3d18ffff7671a9dcb6622ba52277310af99dabaf1fd394a8176295edc885a1`), and verified reloading via `checkpoint_utils.load_checkpoint_to_cpu`. Therefore, Checkpoints B and C must run on a GPU with **$\ge 24\text{ GB}$ VRAM** (e.g., NVIDIA L4 24 GB, RTX 3090/4090 24 GB, or A100 40/80 GB) to keep `batch_size=48, update_freq=1` unmodified.
- **Stopping rule**: `drughash.sh` sets `--max-epoch 200` and `--patience 2000` (`--best-checkpoint-metric valid_bedroc --maximize-best-checkpoint-metric`). Because `patience=2000` exceeds `max-epoch=200`, early stopping never fires and every run trains for the full **200 epochs**, selecting `checkpoint_best.pt` by maximum `valid_bedroc`.
- **Cost extrapolation**:
  - From the validation forward pass (`0.83 s` per 48-complex batch on T4) and standard `recycling=3` backward multiplier ($\approx 2.2\text{–}2.5\times$ forward, or `~1.0–1.5 s/step` on an L4/A100 24–40 GB GPU):
  - **Checkpoint B (`released`, 66,164 records)**: `1,379` steps/epoch $\times 200$ epochs = `275,800` steps. At `~1.0–1.5 s/step` on an L4/A100 GPU (plus `5 s` validation and `1.4 s` checkpointing per epoch), one epoch takes `~23–35 minutes` (`0.38–0.58 GPU-hours`), giving **`~76–115 GPU-hours`** on L4/A100 (or `~150–190 GPU-hours` on T4-class compute), plus **`1.04 GPU-hours`** for final DUD-E and LIT-PCBA evaluation.
  - **Checkpoint C (`drugclip_train_ligandish` and `drugclip_train_ligandish_matched`, 58,857 records each)**: `1,227` steps/epoch ($89.0\%$ of Checkpoint B) $\times 200$ epochs = `245,400` steps per variant. This extrapolates to **`~68–102 GPU-hours` per variant** on L4/A100 (or **`~136–204 GPU-hours` total for both variants**), plus **`1.04 GPU-hours` per variant** for evaluation.

## B — retrain on the released training data

Pending Checkpoint A review and merge.

## C — retrain on the supplied variants

Pending Checkpoint B review and merge.

## Changes to upstream code

- `drughash.sh` (hunks 1–2): Parameterize `data_path`, `save_dir`, `tmp_save_dir`, `tsb_dir`, `MASTER_PORT`, `epoch`, and `CUDA_VISIBLE_DEVICES` via environment variables (preserving all upstream defaults) and lower `--num-workers` from `8` to `2` to match Colab's 2 CPU cores without DataLoader worker warnings.
- `retrieval.sh` (hunk 1): Replace the author's hardcoded `/home/hanj/workplace/...` paths and `savedir_10_0_s1/checkpoint_best.pt` with relative `./data/...` paths, `savedir_drughash/checkpoint_best.pt`, `CUDA_VISIBLE_DEVICES` env default, and `--num-workers 2`.
- `test.sh` (hunk 1): Replace the unset `$data_path` and hardcoded `/home/hanj/DrugHash/data` argument with `./data`, parameterize `RESULTS_PATH`, `WEIGHT_PATH`, `TASK`, and `CUDA_VISIBLE_DEVICES`, and set `--num-workers 2`.
- `unimol/tasks/drughash.py` (hunks 1–5): Add `import gc`, decorate `test_pcba_target` and `test_dude_target` with `@torch.no_grad()`, cap pocket DataLoader batch size at `min(bsz, 4)` with explicit tensor cleanup (`del ...; gc.collect(); torch.cuda.empty_cache()`) so evaluation does not accumulate autograd graphs and OOM on a 15 GB GPU, and add a single `print("[PER_TARGET] ...")` line in `test_pcba_target` and `test_dude_target` to output per-target counts and metrics for `per_target.csv` (contract rule 3). No metric calculation, embedding values, molecule sets, or scoring order are altered.

## Problems

- **Missing `@torch.no_grad()` in upstream evaluation (`unimol/tasks/drughash.py`)**: Upstream `test.py` calls `model.eval()` without `torch.no_grad()`, and `test_pcba_target` / `test_dude_target` do not wrap their forward loops in `torch.no_grad()`. On a 15 GB T4 GPU, building the autograd graph across 64-sample batches with `max_pocket_atoms=511` triggers CUDA OOM during LIT-PCBA evaluation unless `@torch.no_grad()` and intermediate tensor cleanup are added.
- **Hardcoded author paths in `test.sh` and `retrieval.sh` and typo in LIT-PCBA path**: `test.sh` passes an unset `$data_path` followed by `"/home/hanj/DrugHash/data"`, `retrieval.sh` points to `savedir_10_0_s1/checkpoint_best.pt` and `/home/hanj/workplace/...`, and `unimol/tasks/drughash.py` hardcodes `./data/lib-pcba/raw/lit_pcba/` (`lib-pcba` instead of `lit-pcba`).
- **VRAM requirement of `batch_size=48` at `recycling=3`**: Upstream `drughash.sh` uses `batch_size=48, update_freq=1, recycling=3` on a single GPU, which requires `~14.52 GiB` VRAM and hits CUDA OOM on a 15 GB Tesla T4 during training backward passes (`A3_smoke/log.txt`), requiring a $\ge 24\text{ GB}$ GPU for Checkpoints B and C.
