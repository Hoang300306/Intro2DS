"""Build a per-target CSV (contract rule 3) from a DrugHash test.py log.

Reads the `[PER_TARGET] <TAG> <target_id> ...` lines emitted by the print-only patch in
`unimol/tasks/drughash.py` without recomputing any metric.

Usage:
  python make_per_target.py DUDE A2_reproduce/log.txt A2_reproduce/per_target_DUDE.csv
  python make_per_target.py PCBA A2_reproduce/log.txt A2_reproduce/per_target_PCBA.csv
"""
import csv
import re
import sys
import numpy as np

tag, log_path, out_csv = sys.argv[1:4]
pat = re.compile(
    rf"\[PER_TARGET\]\s+{re.escape(tag)}\s+(\S+)\s+"
    r"n_actives=(\d+)\s+n_total=(\d+)\s+"
    r"auroc=([\d.eE+-]+)\s+bedroc=([\d.eE+-]+)\s+"
    r"ef_0\.005=([\d.eE+-]+)\s+ef_0\.01=([\d.eE+-]+)\s+"
    r"ef_0\.02=([\d.eE+-]+)\s+ef_0\.05=([\d.eE+-]+)"
)

rows = {}
with open(log_path, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n").split("\r")[-1]
        m = pat.search(line)
        if m:
            t = m.group(1)
            if t in rows:
                sys.exit(f"Error: target {t} appears twice for {tag} in {log_path}")
            rows[t] = [
                t,
                int(m.group(2)),
                int(m.group(3)),
                float(m.group(4)),
                float(m.group(5)),
                float(m.group(6)),
                float(m.group(7)),
                float(m.group(8)),
                float(m.group(9)),
            ]

if not rows:
    sys.exit(f"Error: no [PER_TARGET] {tag} lines found in {log_path}")

cols = [
    "target_id",
    "n_actives",
    "n_total",
    "auroc",
    "bedroc",
    "ef_0.005",
    "ef_0.01",
    "ef_0.02",
    "ef_0.05",
]
with open(out_csv, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for t in sorted(rows):
        w.writerow(rows[t])

print(f"Wrote {len(rows)} targets -> {out_csv}")
for idx, col in enumerate(cols[3:], start=3):
    vals = [r[idx] for r in rows.values()]
    print(f"  mean {col}: {np.mean(vals):.6f}")

