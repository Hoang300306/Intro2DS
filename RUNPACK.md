# The run package

Three of you cannot run your own training, and one of you cannot run your own evaluation. There is
one machine and one operator. A **run package** is how you hand a run over so that it executes
unattended, stops for a reason you can read, and comes back as evidence rather than as a story.

Two packages have now worked on this machine — a parameterised notebook ([#7]) and a papermill
package with a manifest-verified resume ([#4]). Both still stopped on something. Every rule below is
either what they had in common or what broke anyway, with what it cost.

This is not extra work. It is the work you would do anyway to re-run your own experiment in three
months, written down once so that somebody else can press the button.

## What you send

A single directory, or a zip of one, containing:

| | |
|---|---|
| `README_RUN.md` | the one command that starts it, what it needs (disk, RAM, GPU, which hosts it reaches), and **every point at which it stops** |
| the entry point | a parameterised notebook (papermill) or a driver script, taking the GPU index as a parameter |
| everything else it needs | your lockfile, your `changes.diff`, your helper scripts |

Nothing else. Not the upstream repository — the package clones it at your pinned SHA and verifies
`rev-parse HEAD` against it.

## The eight rules

**1. One config cell, and every path in it.** No absolute path anywhere else. The machine's layout
is not yours, and a path buried in cell 14 is found at minute 50 of a run.

**2. Pin the GPU by index, and assert that exactly one is visible.** `devices="auto"` takes every
visible GPU and silently switches to DDP. That is a different recipe, not a faster run, and it will
quietly invalidate a comparison between your own arms. Three GPUs share this box and one is pinned
per job.

**3. Build the environment from your A1 lockfile and abort if `pip freeze` disagrees.** Not "install
the requirements" — install, then compare, then stop on any difference. This is the step that catches
a dependency that resolved differently today than it did at A1, which has already happened here
twice.

**4. Prove the data before spending anything.** `--check-source` is the first expensive-adjacent
thing the package does, so that a bad or partial download surfaces in seconds instead of after a
training run. Contract rule 7.

**5. Every expensive step idempotent, behind a marker.** A re-run after a fix must cost minutes, not
hours. Assume your package will be run more than once: both working packages were, and the one whose
run was interrupted by losing the machine will resume for the price of an environment build rather
than from the beginning.

**6. Each step fails loudly, and nothing cosmetic is ever fatal.** If you parse something, assert the
parse and print what you could not parse:

```python
m = re.search(r"CUDA (?:UMD )?Version:\s*(\d+)\.(\d+)", smi.stdout)
assert m, "no CUDA version in the nvidia-smi header:\n" + smi.stdout
```

A package stopped here because this driver no longer prints `CUDA Version:` — it prints
`CUDA UMD Version:` — while the value was used only to choose a wheel tag that was pinned anyway. A
cosmetic parse killed a run it had no business blocking, and an `AttributeError: 'NoneType'` does not
say so.

**7. A stop condition must match the single-item case as well as the all-item case.**
`--until 'Average EF_0\.05:'` never fires when one target is scored, so the process ran past its
evaluation into a full training epoch. Thirty-nine minutes. `--until 'EF_0\.05:'` matches both.

**8. Record what each step cost, with the GPU it ran on.** `out/timings.json`: step name, wall clock,
GPU index, and `nvidia-smi` at the time. **This box is shared.** Another user's job has twice been
holding a GPU at 78–100 % while a submission was being timed. Without the per-step record, a
contended number silently becomes your B and C budget.

Contract rules 8 and 9 apply inside a package as much as outside it: do not edit a script while the
job is running, and do not put `set -o pipefail` upstream of a pipe into `head`.

## What comes back to you

`out/` and the executed notebook. `out/timings.json` as above, and — where a budget decision depends
on it — a per-epoch cost file. Keep the logs whole; slice them afterwards.

If your package can read a `prev_out/` from an earlier stage, read it and report what it found before
doing anything. One package did this and got the A1/A2 state right on the first try, which is how its
operator knew the run was starting from the state the submission claims.

## What the operator will change

If a package stops on something specific to this machine, the operator makes the **smallest** change
that gets past it, in a copy with a suffix, leaving your original byte-identical — and tells you what
it was so you can fold it into your copy. The executed notebook you get back is the copy's.

Nothing else is changed on your behalf. If the package stops on something that is yours, it stops and
you hear about it.

## Before you send it

- [ ] every path is in the config cell
- [ ] GPU pinned by index, exactly-one asserted
- [ ] environment built from the A1 lockfile, with the `pip freeze` comparison and its abort
- [ ] `--check-source` runs before anything expensive
- [ ] each expensive step has a marker and skips when it is set
- [ ] every parse asserted, with the unparsed text in the message
- [ ] stop patterns match both one item and all items
- [ ] `out/timings.json` records step, wall clock and GPU
- [ ] `README_RUN.md` lists the requirements and every stop point
- [ ] you have run it end to end somewhere, even on a subset

Last one matters most. A package nobody has executed is a guess, and it is cheaper to find that out
on your own machine with a ten-record subset than on the queue.

[#4]: https://github.com/kongwoang/Intro2DS/issues/4
[#7]: https://github.com/kongwoang/Intro2DS/issues/7
