"""Experiment 4: effect of scaling before vs. after the split.

Our main pipeline (exp2) fits the scaler on the training set only. The authors'
R script scales the full dataset before splitting, so test-set information
reaches the training features. Here we run the authors' order over the same
50 seeds and compare with the clean results from Experiment 2.

Output: results/exp4_leaky_per_seed.csv, results/exp4_comparison.csv
"""
from pathlib import Path

import pandas as pd

from common import BASE_SEED, MODEL_NAMES, fit_and_evaluate, load_data

N_SEEDS = 50
RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ["accuracy", "sensitivity", "f1", "auc"]


def main():
    df = load_data()
    rows = []
    for seed in range(BASE_SEED, BASE_SEED + N_SEEDS):
        res = fit_and_evaluate(df, seed, leaky=True, include_extra=False,
                               models_only=MODEL_NAMES)
        for name in MODEL_NAMES:
            rows.append({"seed": seed, "model": name, **res[name]})
    leaky = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    leaky.round(6).to_csv(RESULTS / "exp4_leaky_per_seed.csv", index=False)

    clean = pd.read_csv(RESULTS / "exp2_per_seed.csv")
    out = []
    for name in MODEL_NAMES:
        c = clean[clean["model"] == name].set_index("seed")
        l = leaky[leaky["model"] == name].set_index("seed")
        row = {"model": name}
        for m in METRICS:
            diff = (l[m] - c[m])
            row[f"{m}_clean_mean"] = round(c[m].mean(), 4)
            row[f"{m}_leaky_mean"] = round(l[m].mean(), 4)
            row[f"{m}_diff_mean"] = round(diff.mean(), 4)
            row[f"{m}_diff_sd"] = round(diff.std(ddof=1), 4)
        out.append(row)
    comp = pd.DataFrame(out)
    comp.to_csv(RESULTS / "exp4_comparison.csv", index=False)
    print(comp[["model", "accuracy_clean_mean", "accuracy_leaky_mean",
                "accuracy_diff_mean", "accuracy_diff_sd", "auc_diff_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
