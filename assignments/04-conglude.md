# 04-conglude — ConGLUDe

| | |
|---|---|
| **Model** | ConGLUDe (ICML 2026) |
| **Upstream repository** | https://github.com/ml-jku/conglude |
| **Benchmarks** | DUD-E and LIT-PCBA (`python download_data.py --dataset_name vs`). The repository also evaluates pocket-prediction and pocket-ranking sets; you are not asked for those, so do not download them |
| **Your directory** | `submissions/04-conglude/` |
| **Your branch** | `sub/04-conglude` |

You are one of several people, each on a different model. Nothing here depends on anyone else.

## Getting set up

```bash
git clone https://github.com/kongwoang/Intro2DS.git
cd Intro2DS
cp -r submissions/_TEMPLATE submissions/04-conglude
git checkout -b sub/04-conglude
```

**Read [`../CONTRACT.md`](../CONTRACT.md) before you touch a GPU.** It is ten short rules and every
one of them exists because breaking it has already cost somebody a run.

Everything you are told to run is in this repository: `tools/apply_variant.py` builds your variants,
and `scripts/validate_submission.py` is what CI runs on your pull request — run it yourself first,
it is quicker than waiting for CI.

Questions and problems go in a **GitHub issue in this repository**, titled with your id, not a DM:
an answer one person needs is usually one everybody needs.

## What this study is

We are measuring two things about published virtual-screening models: how well their reported
numbers reproduce from the released artifacts, and how sensitive those numbers are to the exact
composition of the training set. Your job is to produce **trustworthy numbers** for ConGLUDe.
Interpretation is not your problem; accuracy and honest reporting are.

## Released artifacts

Training data on Zenodo (record 20354834) — the archives `LB_train_val.zip` and `SB_train_val.zip`. A checkpoint is under `checkpoints/` in the repository.

## What we already checked for you

We hold `LB_train_val.zip` from Zenodo (7,855,192,840 bytes, md5 `cfd25fcc9c275b994560b0a6d0dd1147`, matching the record) and built the variants from the `raw/smiles_files` tree inside it. Note that `unzip` 6.00 cannot read this archive because it is zip64 and over 4 GB; use 7-Zip or Python's `zipfile`, and check the md5 rather than trusting `unzip -t`.

## Notes specific to this model

**This corpus needs one extra step, and getting it wrong would invalidate your comparison.** The release ships a `processed/` tree — `ligand_embeddings/descriptors.dat` at 1.5 GB and per-target graphs at 6.3 GB — which is *derived* from the raw SMILES files. A variant changes those SMILES, so `processed/` has to be regenerated from them.

That means you must **also regenerate `processed/` for your checkpoint-B run**. If checkpoint B uses the shipped features and checkpoint C uses freshly computed ones, any change in the feature code between the release and today becomes a difference between your two arms, and the comparison stops meaning anything. Regenerate both, from the same code, and say in your report that you did.

The README will tell you the opposite: *all downloaded datasets except `SB_train_val` are already processed*. That is true of the released data and false of yours. The order is download, then apply the variant to `raw/smiles_files`, then `python process_data.py --dataset_name LB_train_val`, then train — and check that the `processed/` files really changed. Skip the reprocessing and the run trains on the shipped features, which still contain every molecule the variant removed; it will finish cleanly and tell you the variant made no difference.

Budget for this in your A3 estimate — it is real cost on top of training, and it is one reason your A3 number matters.

Only the LB (ligand-based) training data is covered. If the paper's main results use the SB variant, say so at A2 and stop before C.

**`python eval.py` as shipped does not evaluate DUD-E or LIT-PCBA.** In `configs/datamodule/test_datasets/test_datasets.yaml` every dataset except `default_vs` is commented out, and `default_vs` is a generic placeholder pointing at a directory that is not a benchmark. Uncomment `dude` and `litpcba` and drop `default_vs` from the list; that edit belongs in `code/changes.diff` with its one-line justification. Run verbatim it would hand you confident numbers for the wrong data.

**A session that dies does not cost you the run**, but you have to ask for the resume: `python train.py checkpoint_name=<name>` continues from a saved checkpoint, as the README documents. Keep `checkpoints/ConGLUDe/` on storage that survives the session, and say in your report how many times each arm was resumed.

**Pass `logger=null` when you train.** `configs/train.yaml` defaults to `logger: wb`, so a training run will try to log to Weights & Biases and will upload the resolved config, variant name included, to whatever workspace is configured on the machine.

**The seed is a Hydra field**: `python train.py seed=0`. Note that `configs/trainer/default.yaml` sets `deterministic: false`, so two runs with the same seed are not bitwise identical. Do not try to fix that — record it as a limitation.

**The checkpoint rule is already unambiguous**: `save_top_k: 1`, `save_last: false`, `monitor: avg_val/virtual_screening/bedroc`, `mode: max`. Exactly one checkpoint survives and it is the best by that metric. State it with its source.

**Cost: `max_epochs: 500` with early stopping at `patience: 50`.** Report the per-epoch time and the epoch your B run actually stopped at. B and C may stop at different epochs; that is the model's own rule, so record it and do not override it.

**Which EF cutoffs you get depends on the path.** `model.py` builds `VirtualScreeningMetrics(ef_fractions=[0.05])` for the structure-based train and validation loops, but the **test** path and the ligand-based loops construct it with its defaults, which are `[0.005, 0.01, 0.05]`. So fill `ef_0.005`, `ef_0.01` and `ef_0.05` from the test run and leave only `ef_0.02` empty. BEDROC is at alpha 80.5. The metric class writes a per-target CSV itself when `save_per_target_csv` is on, so `per_target.csv` needs no patch to the evaluator — point at the file it produces. It carries no `n_actives` or `n_total`, though, and those are required: build them **outside the repository** from the benchmark `actives.txt` and `inactives.txt` and join on the protein column. Doing it that way leaves the evaluator untouched, which is worth more than the convenience of adding two columns inside it.

**Process `SB_train_val` once and reuse it.** The variants touch only the LB corpus, so SB must be identical in B and in every C run — and `process_data.py` downloads PDB files from RCSB, which can return something different on a later day. Process it once, record the hashes of what it produced, and reuse that tree. Only the LB `processed/` tree is regenerated per arm, because only LB changes.

The repository also ships agent command files under `.claude/`. If you use them, the evaluation path and the configs are still yours to keep fixed, and `code/frozen.sha256` is what will catch it if they are not.

---

# Checkpoint A — environment, reproduction, smoke train

**One pull request containing all three parts.** Nothing expensive happens until this is merged.

The cost here is A2, and it scales with how many benchmark sets your model reports — a model with
six of them has cost 2.7 GPU-hours, so treat **a few GPU-hours** as normal and report what you
actually used. What checkpoint A must not do is approach the cost of a retrain. If your scoring
looks like it will run past roughly five GPU-hours, say so in the pull request before you spend it,
rather than after.

## A1 — environment  → `A1_env/`

Build the environment the repository asks for, then commit:

| file | content |
|---|---|
| `environment.yml` or `requirements.txt` | the **resolved** versions, not the loose spec |
| `nvidia-smi.txt` | the output, verbatim |
| `import_test.txt` | importing the model package, then printing `torch.__version__`, `torch.version.cuda`, `torch.cuda.is_available()` |
| `summary.json` | `stage` = `"A1_env"` |

Then produce `code/frozen.sha256` — a `sha256sum` listing of the files that compute metrics and load
benchmarks. For this repository that means the evaluation entry point and its metric computation. Err on the side of listing too many files.

**Generate it once, here, and never regenerate it.** CI uses it to detect whether the evaluation
path moved under your feet between checkpoints. If your repository prints only macro means and you
need the per-target dump that contract rule 3 allows, **apply it before you generate this file** —
otherwise the checksum describes code that never scored anything.

### What scoring these benchmarks actually costs

Measured, so you can tell a slow setup from an expensive job. The libraries are:

| benchmark | targets | molecules scored |
|---|---:|---:|
| DUD-E | 102 | 1,433,536 |
| DEKOIS 2.0 | 81 | 100,342 |
| LIT-PCBA | 15 | 2,808,770 raw / 2,807,612 processed |

**LIT-PCBA's own split overlaps.** 120 lines in the `inactives.smi` files carry a SMILES that also
appears in an `actives.smi` — ALDH1 alone goes from 7,168 active lines to 7,199 molecules an
evaluator that labels by SMILES membership will call active. Whether your evaluator resolves those
as active, inactive or duplicate depends on how it builds its label, so **put the count your own
evaluator used in `n_actives`**, not the line count of the file, and say in `REPORT.md` which rule
it applied. Do not deduplicate the benchmark.

The two LIT-PCBA figures are not a typo: the released SMILES files hold 10,033 actives and
2,798,737 inactives, and one of the processed LMDB releases built from them holds 1,158 fewer
molecules. Report which form you scored.

**The upstream LIT-PCBA download is dead.** `drugdesign.unistra.fr/LIT-PCBA/Files/full_data.tgz`
redirects to `lab.drugdesign.unistra.fr` and returns 404, as does the `LIT-PCBA_full.tar.gz` link on
the group's current page — checked 2026-10-27. Scripts that fetch it without checking, which
includes at least one upstream `download_pcba.sh`, print success and leave you an empty directory.
We hold the original archive (`full_data.tgz`, 53,808,890 bytes, sha256
`93467a5b2a51d303ae7a5e84aa66aae7f371e0502adb006d24aa68905b2b9a7d`, md5
`46d7573a9cdbb0e62140433c565cee55`), fetched before the link broke; ask in your issue rather than
looking for a re-host. Note that the processed LMDB copies circulating with the DrugCLIP-family
releases are **not** interchangeable with it: a model that reads `actives.smi` cannot use them.

One Uni-Mol-based evaluator in this study scored all of DUD-E in **0.53 GPU-hours on an RTX 3060**,
which is **1.3 ms per molecule**. If your own rate is an order of magnitude worse than that, the
problem is your setup and not the benchmark: profile one target before you spend a quota on all of
them. The usual suspects are a `num_workers` that does not match the machine (eight workers on two
vCPUs is slower than none), fp16 not actually being active, and a dataloader rebuilt per target.

`num_workers` and batch size are execution knobs, not metrics; set them to suit your machine and
record what you used. Anything that changes **what** is computed has to be proved harmless: re-score
one target you have already done and show the per-target numbers unchanged.

### Verify your download now

Your variants are built from the released training file, and the applier checks your copy against
the digest we recorded before it writes anything. Do that check **here**, while it is free:

```bash
python tools/apply_variant.py --check-source <one of your specs> <your released training file>
```

It verifies and exits without writing. Put the digest it prints in `summary.json` under
`environment.source_digest_ok`, or quote it in `REPORT.md`.

Checking at checkpoint A rather than at C is the point: a release that differs from ours fails this
in minutes, instead of after you have paid for a full checkpoint-B run.

**If a pin no longer resolves**, move it to the nearest published release of the same line, record
it in `code/changes.diff` with its one-line justification, and carry on — a pinned pre-release that
has since been removed from PyPI is an index fact, not a change to the model. Do not loosen the pin
to a range, and do not spend hours compiling a source-only package that nothing in the repository
imports: check whether it is imported, and if it is not, drop it and say so. If the package is
imported, or you are unsure, open an issue instead of guessing.

## A2 — reproduce the published numbers  → `A2_reproduce/`   ← hard gate

Score the **released checkpoint** on the benchmarks above, using the repository's own evaluation
script, unmodified.

Then find the matching number **in the paper** and record, in `summary.json` under
`published_reference`: the metric, its value, **which table or section it comes from**, and your
relative gap.

**Name the metric first.** In `summary.json`, `published_reference.metric` is the metric **the paper
itself leads with** for that benchmark, and `published_reference.source` is the table or section it
appears in. Decide that before you compute your gap — the gate applies to the metric you named, so
picking it afterwards would just be choosing whichever number happens to pass.

Mark it: set `published_reference.gate = true` on **exactly one** result. CI rejects zero and
rejects two. Every other benchmark you score still reports its `relative_gap_pct`, and none of them
is gated — so scoring more than you were asked to can never block you.

**The gate is 10 % relative on that metric.** Outside it: open an issue with your evidence and stop.
Do not go on to A3. A documented non-reproduction is a real result and is not your fault.

**If no published number is reachable from published artifacts at all** — the checkpoint the paper
scored was never released, or the benchmark files its evaluator reads were never released — then say
so in `published_reference.blocked` on the gated entry, with which artifact is missing and where you
looked. That entry then passes on the explanation instead of on a gap. Do not reconstruct the
missing artifact from a third-party source and compare that to the paper: a number from a rebuilt
benchmark is not a reproduction, and presenting it as one would be worse than reporting nothing.
Open an issue first either way.

**If the paper reports nothing for a benchmark you scored** — which happens, since we ask for
benchmarks a paper does not always cover — say so in `published_reference.unpublished`, naming the
tables you checked. That entry keeps its metrics and its `per_target.csv` and needs no gap. Never
attribute another method's number to this one, and do not gate on it.

**`results` is for benchmarks you scored.** A benchmark you could not run at all does not belong
there as an empty entry; it belongs in `REPORT.md`, said plainly, with what was missing.

Deliver `summary.json`, `per_target.csv` and `log.txt`.

`per_target.csv` has one row per benchmark target and is **not optional** (contract rule 3).
`target_id`, `n_actives` and `n_total` are always required. The metric columns — `auroc`, `bedroc`,
`ef_0.005`, `ef_0.01`, `ef_0.02`, `ef_0.05` — are required **wherever your model's own evaluation
computes them**; leave a column empty where it does not, and say which in `REPORT.md`. Do not invent
a metric your repository does not compute, and do not quietly substitute a different one.

**Also record the BEDROC alpha your code uses**, as `results[].bedroc_alpha`. Implementations
differ — 80.5 and 85 are both in use — and one is not comparable with the other. Read it out of the
code, do not assume it.

**And record the SHA256 of the checkpoint file you scored.** Some of these repositories load each
other's checkpoints without raising anything at all, so a mix-up produces numbers rather than an
error.

**Two kinds of edit to the evaluation path are allowed**, and only these two: adding a print or a
written row so that per-target numbers come out (contract rule 3 says so already), and registering
the benchmark you were asked to score. They appear in `code/changes.diff` like any other edit, with
a one-line justification in `REPORT.md` (contract rule 2) — do not invent a second patch file, and
do put the diff's sha256 in `summary.json`, which is how CI holds it identical across A2, B and C.
Do not touch how a metric is computed, which molecules are scored, or the order they are scored in
— a patch that changes a number is a different experiment. If you think you need any other change,
open an issue first.

## A3 — smoke train, and the cost estimate  → `A3_smoke/`

Train for **one epoch on a small subset** — a few hundred training groups is plenty. The point is
not a useful model. The point is proof that the training path runs end to end on your machine,
writes a checkpoint, and that the checkpoint loads again.

Deliver `summary.json`, `log.txt`, and in `REPORT.md`:

- how long one epoch took, on what subset
- **your extrapolated cost for checkpoint B, and for each variant in checkpoint C**
- what you extrapolated from
- **what stops a run** — a fixed epoch count, or an early-stopping rule — and where that is
  configured. Several of these repositories set a high epoch cap and rely on early stopping, so
  multiplying your per-epoch time by the cap can overstate the cost many times over, while assuming
  an early stop is a guess. Say which you did.

We approve the expensive runs from that estimate. A careless guess here gets your run either blocked
or wasted.

**Then stop. Open the pull request and wait for it to be merged.**

---

# Checkpoint B — retrain on the released training data  → `B_retrain_released/`

Only after checkpoint A is merged.

Retrain from scratch on the **released** training data, with the released configuration, a fixed
seed, and the checkpoint selection rule the repository specifies (contract rule 4).

This is the baseline that checkpoint C is compared against. It is half the measurement, not a
formality.

Deliver `summary.json` with `training_data.split_id = "released"`, `per_target.csv`, `log.txt`, and
the checkpoint's SHA256.

In `REPORT.md`, say how your retrained model compares to the released checkpoint you scored at A2.
They are usually **not** identical, and that difference is worth recording rather than hiding.

---

# Checkpoint C — retrain on the supplied variants  → `C_retrain_variants/<variant_id>/`

Only after checkpoint B is merged.

Your variants replace the raw SMILES directory `LB_train_val/raw/smiles_files` of the ligand-based training corpus.

**You build them yourself from the released data you already have.** We do not send you training
data: a variant differs from the released file only in which records it keeps, so you get a small
spec saying which — tens of kilobytes instead of a gigabyte — and build it locally.

The exact commands for your variants:


**`conglude_ligandish`** — 1 file to build:

```bash
# replaces the released directory: LB_train_val/raw/smiles_files
python tools/apply_variant.py \
    splits/specs/conglude_ligandish/conglude_ligandish.json.gz \
    <your released LB_train_val/raw/smiles_files> \
    <where to write it>
```

**`conglude_ligandish_matched`** — 1 file to build:

```bash
# replaces the released directory: LB_train_val/raw/smiles_files
python tools/apply_variant.py \
    splits/specs/conglude_ligandish_matched/conglude_ligandish_matched.json.gz \
    <your released LB_train_val/raw/smiles_files> \
    <where to write it>
```

The script verifies your released input against the digest we recorded **before it writes
anything**, and verifies its own output afterwards. Both passing proves your download matches the
input the variant was built from and that the filter applied correctly.

It needs the `lmdb` package only for LMDB specs, which your model already requires.

If a check fails: **stop, do not train, open an issue with the message.** Usually it means your
released download differs from ours, which is itself worth knowing.

Then, for each variant:

1. Retrain with **the same seed, configuration, checkpoint rule and code as checkpoint B**. The input
   file is the only thing that changes (contract rule 6).
2. Record `split_id` in `summary.json`, and one `training_data.files` entry per file you built,
   each with `path` and `content_digest` — the full digest the script printed, not its first
   characters. CI compares every one against `splits/MANIFEST.json` and now rejects a missing
   entry, so list all of your files, not just one.
3. Deliver `C_retrain_variants/<variant_id>/` with `summary.json`, `per_target.csv` and `log.txt`.

---

## What makes a good submission

Per-target numbers. An empty or fully justified diff. One seed throughout. A stated checkpoint rule
with its source. An honest `Problems` section.

Not a flattering number.
