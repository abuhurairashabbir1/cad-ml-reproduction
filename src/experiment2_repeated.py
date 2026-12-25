"""Experiment 2: repeated runs over 50 seeds (111 to 160).

Each seed gives a new stratified split and new model randomness.
Outputs:
  results/exp2_per_seed.csv   one row per (seed, model)
  results/exp2_summary.csv    mean and SD per model and metric
"""
from pathlib import Path

import pandas as pd

from common import (BASE_SEED, EXTRA_NAMES, MODEL_NAMES, PAPER_TABLE2,
                    fit_and_evaluate, load_data)

N_SEEDS = 50
RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ["accuracy", "sensitivity", "f1", "auc"]


def main():
    df = load_data()
    rows = []
    for seed in range(BASE_SEED, BASE_SEED + N_SEEDS):
        res = fit_and_evaluate(df, seed)
        for name in MODEL_NAMES + EXTRA_NAMES:
            rows.append({"seed": seed, "model": name, **res[name]})
        print(f"seed {seed} done", flush=True)

    per_seed = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    per_seed.round(6).to_csv(RESULTS / "exp2_per_seed.csv", index=False)

    summary_rows = []
    for name in MODEL_NAMES + EXTRA_NAMES:
        sub = per_seed[per_seed["model"] == name]
        row = {"model": name}
        for m in METRICS:
            row[f"{m}_mean"] = round(sub[m].mean(), 4)
            row[f"{m}_sd"] = round(sub[m].std(ddof=1), 4)
        row["acc_paper"] = PAPER_TABLE2[name][0] if name in PAPER_TABLE2 else None
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "exp2_summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
