"""
Supplementary File 1 - Monte Carlo simulation of the question weights.

Reproduces the weight scenarios of Table VII and Table S2 of the paper
"Diagnosing and Prioritizing Digital Transformation in SMEs".

Requirements: Python 3.9+, NumPy (with numpy.random.default_rng) and
openpyxl. Run:
    python weight_simulation.py Supplementary_File_1_Weight_robustness.xlsx

The script reads the "Data", "Calculation" and "Weights" sheets of the
workbook (anonymized organization codes, question numbers, weights,
response values and strategic ranks).

Scenarios (10,000 runs each, generated in this order from one seed):
  1. +/-20%  : each original weight multiplied by a factor ~ U(0.8, 1.2)
  2. +/-50%  : each original weight multiplied by a factor ~ U(0.5, 1.5)
  3. random  : original weights discarded; each weight ~ U(1, 9)
In every run, one value is drawn per question and applied to all
organizations, because a weight is a property of the question.
The descriptive question (Technological Infrastructure, question 4)
has no weight and is excluded from every scenario.

Decision rule (Eq. 3): among the m = 3 highest-ranked areas, the area
with the largest PTd is recommended; ties go to the better-ranked area.
"""
import sys

import numpy as np
from openpyxl import load_workbook

SEED = 2026
RUNS = 10_000
M = 3
AREAS = ["Logistics", "Operations", "Marketing", "R&D",
         "Technological Infrastructure", "Maintenance"]


def load(path):
    wb = load_workbook(path, read_only=True)
    rows = lambda name, cols: [[r[c] for c in cols] for r in
                               wb[name].iter_rows(min_row=2, values_only=True) if r[0]]
    d = {"data": rows("Data", (0, 1, 2, 4, 5)),
         "rank": rows("Calculation", (0, 1, 2)),
         "weights": rows("Weights", (0, 1, 3))}
    orgs = sorted({r[0] for r in d["data"]},
                  key=lambda c: (c != "A", int(c[1:]) if c != "A" else 0))
    keys = [(w[0], w[1]) for w in d["weights"]]
    p0 = np.array([w[2] for w in d["weights"]], dtype=float)
    k_index = {k: i for i, k in enumerate(keys)}
    # present[o, a, q] = 1 if organization o answered question q of area a
    present = np.zeros((len(orgs), len(AREAS), len(keys)))
    value = np.zeros_like(present)
    for org, area, q, _, r in d["data"]:
        i, j, k = orgs.index(org), AREAS.index(area), k_index[(area, q)]
        present[i, j, k] = 1.0
        value[i, j, k] = r or 0.0
    rank = np.zeros((len(orgs), len(AREAS)))
    for org, area, rho in d["rank"]:
        rank[orgs.index(org), AREAS.index(area)] = rho
    return orgs, keys, p0, present, value, rank


def ptd(weights, present, value):
    w = present * np.where(p0 > 0, weights, 0.0)  # descriptive item excluded
    return 1.0 - (w * value).sum(axis=2) / w.sum(axis=2)


def recommend(ptd_values, rank, m=M):
    score = np.where(rank <= m, ptd_values - rank * 1e-9, -np.inf)
    return score.argmax(axis=1)


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "Supplementary_File_1_Weight_robustness.xlsx"
    orgs, keys, p0, present, value, rank = load(path)
    reference = recommend(ptd(p0, present, value), rank)
    rng = np.random.default_rng(SEED)
    n_q = len(keys)
    scenarios = [
        ("+/-20%", lambda: p0 * rng.uniform(0.8, 1.2, n_q)),
        ("+/-50%", lambda: p0 * rng.uniform(0.5, 1.5, n_q)),
        ("random 1-9", lambda: rng.uniform(1.0, 9.0, n_q)),
    ]
    results = {}
    for name, draw in scenarios:
        kept = np.zeros((RUNS, len(orgs)), dtype=int)
        log_top = np.zeros(RUNS, dtype=int)
        rd_bottom = np.zeros(RUNS, dtype=int)
        for run in range(RUNS):
            values = ptd(draw(), present, value)
            kept[run] = recommend(values, rank) == reference
            means = values.mean(axis=0)
            log_top[run] = means.argmax() == AREAS.index("Logistics")
            rd_bottom[run] = means.argmin() == AREAS.index("R&D")
        per_run = kept.sum(axis=1)
        results[name] = dict(kept=kept, log_top=log_top, rd_bottom=rd_bottom)
        print(f"\n{name}")
        print(f"  recommendations preserved: {kept.mean() * 100:.2f}%")
        print(f"  worst run (organizations unchanged): {per_run.min()}")
        print(f"  runs with all 15 unchanged: {(per_run == len(orgs)).mean() * 100:.2f}%")
        print(f"  runs with Logistics highest / R&D lowest mean PTd: "
              f"{log_top.mean() * 100:.2f}% / {rd_bottom.mean() * 100:.2f}%")
        print("  per organization: " + ", ".join(
            f"{o} {v * 100:.1f}%" for o, v in zip(orgs, kept.mean(axis=0))))
    if "--save" in sys.argv:  # stores the runs used to fill the Runs_* sheets
        np.savez_compressed("runs.npz", orgs=orgs,
                            **{f"{n}|{k}": v for n, d in results.items() for k, v in d.items()})