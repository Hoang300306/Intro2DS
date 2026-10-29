# 02-hypseek — HypSeek

| | |
|---|---|
| **Model** | HypSeek (AAAI 2026) |
| **Upstream repository** | https://github.com/jianhuiwemi/HypSeek |
| **Benchmarks** | DUD-E, DEKOIS 2.0, and the FEP sets the repository evaluates on |
| **Your directory** | `submissions/02-hypseek/` |
| **Your branch** | `sub/02-hypseek` |

You are one of several people, each on a different model. Nothing here depends on anyone else.

## Getting set up

```bash
git clone https://github.com/kongwoang/Intro2DS.git
cd Intro2DS
cp -r submissions/_TEMPLATE submissions/02-hypseek
git checkout -b sub/02-hypseek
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
composition of the training set. Your job is to produce **trustworthy numbers** for HypSeek.
Interpretation is not your problem; accuracy and honest reporting are.

## Released artifacts

The repository consumes the training corpus released by LigUnity (figshare 10.6084/m9.figshare.27966819, `train_label.zip` plus the blend LMDBs). **It publishes no checkpoint of its own and links none** — see the notes below for what exists and what to do about it. The processed benchmarks come from LigUnity too: Dekois 2.0 from figshare 10.6084/m9.figshare.27967422 (`DEKOIS_2.0x.zip`, 2,599,906,193 bytes, md5 `bc334226eb8dbdedf00473ac7d2e9b10`), and DUD-E with LIT-PCBA from the DrugCLIP Google Drive release, folder `1zW1MGpgunynFxTKXC2Q4RgWxZmg6CInV`. The benchmark index JSONs alone are not enough; you need these processed trees.

## What we already checked for you

Read from the repository's own code: `unimol/tasks/train_task.py` lines 514-515 load `train_label_pdbbind_seq.json` and `train_label_blend_seq_full.json` from `self.args.data`. Those are exactly the two files each variant supplies.

## Notes specific to this model

The training task also reads `test_datasets/dude.json`, `PCBA.json` and `dekois.json` and applies its own filter to the training assays, so **the test index files are required for training, not only for evaluation**. Leave that filter alone: it must run identically on the released data and on every variant, or checkpoint B and checkpoint C stop being comparable. `--protein-similarity-thres 1.0` in `train.sh` is part of that released configuration — do not change it.

**Two pins in `environment.yml` are already known to be bad, so do not spend time on them.** `hf-xet==1.1.5rc1` is not on PyPI — that release candidate became `1.1.5` on 2025-06-20 — and pip resolves the whole pip section before installing anything, so the one line fails the entire environment. Use `hf-xet==1.1.5`, or drop it: it is a transfer backend for `huggingface_hub`, which this repository never calls. `torchsort==0.1.10` is source-only on PyPI and will try to compile against your CUDA toolchain; nothing here imports it either, so if that build fails, drop the line. Record both in `code/changes.diff`.

**Both checkpoints exist, but not where the paper tells you to look.** The README names `checkpoint_avg_41-50_vs.pt` for DUD-E and LIT-PCBA and `checkpoint_avg_41-50_rk.pt` for FEP and links neither; the repository has no releases; and `huggingface.co/THU-ATOM/HypSeek-AIRDD` holds only the ranking one. The author posted a Google Drive folder with **both** in a comment on upstream issue 3 (`github.com/jianhuiwemi/HypSeek/issues/3`, 2026-07-23). Use those, and record the SHA256 of each file you downloaded. Note in `REPORT.md` that the artifact is reachable only from an issue thread and not from the paper, the README or any release — that is a finding about the release and it is worth one sentence.

What you must still not do is **substitute**: not the ranking checkpoint for screening, and not the `fengb/LigUnity_VS` weights, which are a different architecture behind a near-identical filename.

**The affinity-ranking side is still blocked, for a separate reason.** `test_fep_target` reads `bench/fep/<target>/result_dG.csv` and `bench/jacs_set/<target>_edges.csv` (or `bench/merck/...`) before it computes anything, and neither HypSeek nor LigUnity publishes those files. The LMDBs and `FEP/fep_labels.json` are published and do match each other; the CSVs the evaluator needs are not. **Do not rebuild them** from Uni-FEP-Benchmarks or the Schrodinger set: the ligand SMILES do not correspond one-to-one, and a correlation computed on a rebuilt benchmark is not a reproduction of the published one.

So **A2 is an ordinary reproduction on the screening side.** Score `checkpoint_avg_41-50_vs.pt` with the unmodified evaluator on DUD-E, DEKOIS and LIT-PCBA — all three read only published LMDBs plus the index JSONs — and gate on a DUD-E metric with a real `relative_gap_pct`. DUD-E has 102 targets and is what the paper leads with; its reported early enrichment is 51.44. Use the screening checkpoint for all three: DEKOIS 2.0 is a screening benchmark like DUD-E, and the README omits it only because it does not mention DEKOIS at all.

The ranking checkpoint is for FEP and nothing else, and **FEP stays blocked** for the separate reason below — so if you report a FEP entry, that entry carries `blocked` and is not the gated one. Do not score DUD-E with the ranking checkpoint: that was a workaround for a missing artifact, and the artifact is not missing.

If one stage ends up scored with two different checkpoints, put each SHA256 in `results[].checkpoint_sha256` instead of forcing both into `run.checkpoint_sha256`.

Checkpoints B and C are unaffected, and this is why they matter more here than elsewhere: they train from scratch, they never needed a released checkpoint, and the comparison between them is internal to your own runs.

One thing to watch in that evaluator: `test_dude` wraps each target in `except ValueError` and **skips it with only a warning** when a pocket comes back empty. A macro mean over 99 targets looks exactly like one over 102. Count the targets that actually scored, put that number in `n_targets`, and grep your log for `Skipping`.

**The checkpoint rule is an average of the last ten epochs, not the best one.** The released files are named `checkpoint_avg_41-50`, `train.sh` runs `--max-epoch 50` and keeps `--keep-last-epochs 10`, and those two facts are one fact: the retention policy exists so that epochs 41-50 can be averaged. So B and C must average their own epochs 41-50, and `checkpoint_best.pt` — which CASF mode does produce — is not what the paper scored. **Uni-Core ships no averaging utility**, so you will write that step yourself: keep it byte-identical between B and C, put it in `run.sh`, and say in `REPORT.md` that the averaging is your implementation of what the filename describes. At A2 your `checkpoint_rule` describes the released artifact rather than a choice of yours, and CI no longer requires it to match the rule you use for training.

**`train.sh` takes a mode, and you want `CASF`.** That is the mode the screening model is trained in: it validates on CASF-2016 and sets `--best-checkpoint-metric valid_bedroc`, which is what produces `checkpoint_best.pt` — useful to have, but not the artifact to score, per the paragraph above. `bash train.sh FEP` passes `--disable-validation` and sets no best-checkpoint metric at all; it is the affinity-ranking configuration, not the screening one.

**A session that dies does not cost you the run.** Uni-Core restores from `checkpoint_last.pt` in `--save-dir` on its own: `restore_file` defaults to that name, and because none of the `--reset-*` flags are set it brings back the optimizer, the LR scheduler and the dataloader position, not just the weights. So B and C can be run in chunks — as long as **`--save-dir` lives on storage that survives the session**, and you never delete `checkpoint_last.pt`. Say in your report how many times each arm was resumed. If you are on one GPU instead of four, that is what makes the long wall clock survivable.

**Two placeholders will stop you before anything runs**: `save_root="/save_root"` in `train.sh` is an absolute path at the filesystem root, which `mkdir -p` cannot create without root, and `DATA_ROOT=/path/test_datasets` in `test.sh` is not a real path. Set both to directories you own.

**`test.sh` runs `pip uninstall -y unimol` on every invocation.** That is deliberate on their side — it forces the local `unimol/` to win on `PYTHONPATH` — but it does mutate your environment, so your A1 `import_test.txt` may stop reproducing after you first evaluate. Note it in `REPORT.md` rather than treating it as a broken environment.

The evaluation prints per-target lines — `[DUD-E] <target> AUC=... BEDROC=... EF=[...]` — so `per_target.csv` needs no patch here. It also writes `saved_mols_embed.npy` and friends **per target**, which is tens of gigabytes over DUD-E and LIT-PCBA. Keep it out of git and budget the disk in A3.

The global batch is 96: four GPUs × `batch_size=24` × `update_freq=1`. If you have fewer GPUs, keep the product at 96 by raising `--update-freq` rather than training on fewer GPUs, which would change the contrastive batch.

**Uni-Core is unpinned by the README. Use `ace6fae1c8479a9751f2bb1e1d6e4047427bc134`**, the revision 03-causalbind recorded in its A1, so that the models in this family share one. Say whether you built it with `--enable-cuda-ext`: the fused kernels change speed rather than arithmetic, but the answer must be the same at A2, B and C. If you have already built a different revision, do not rebuild on my account -- record which one, and we will decide whether it matters.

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
benchmarks. For this repository that means `unimol/tasks/test_task.py`, the metric helpers it calls, and the test-dataset loader. Err on the side of listing too many files.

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

Your variants replace both `train_label_blend_seq_full.json` and `train_label_pdbbind_seq.json` in the training data directory.

**You build them yourself from the released data you already have.** We do not send you training
data: a variant differs from the released file only in which records it keeps, so you get a small
spec saying which — tens of kilobytes instead of a gigabyte — and build it locally.

The exact commands for your variants:


**`pocketaffdb_ligandish`** — 2 files to build (run the command once per file):

```bash
# replaces the released file: train_label_blend_seq_full.json
python tools/apply_variant.py \
    splits/specs/pocketaffdb_ligandish/pocketaffdb_ligandish__train_label_blend_seq_full.json.gz \
    <your released train_label_blend_seq_full.json> \
    <where to write it>
# replaces the released file: train_label_pdbbind_seq.json
python tools/apply_variant.py \
    splits/specs/pocketaffdb_ligandish/pocketaffdb_ligandish__train_label_pdbbind_seq.json.gz \
    <your released train_label_pdbbind_seq.json> \
    <where to write it>
```

**`pocketaffdb_ligandish_matched`** — 2 files to build (run the command once per file):

```bash
# replaces the released file: train_label_blend_seq_full.json
python tools/apply_variant.py \
    splits/specs/pocketaffdb_ligandish_matched/pocketaffdb_ligandish_matched__train_label_blend_seq_full.json.gz \
    <your released train_label_blend_seq_full.json> \
    <where to write it>
# replaces the released file: train_label_pdbbind_seq.json
python tools/apply_variant.py \
    splits/specs/pocketaffdb_ligandish_matched/pocketaffdb_ligandish_matched__train_label_pdbbind_seq.json.gz \
    <your released train_label_pdbbind_seq.json> \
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
