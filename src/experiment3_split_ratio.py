"""Experiment 3: sensitivity to the train/test split ratio.

The paper says it tried 60:40, 70:30 and 80:20 and that the neural network's
metrics did not change. We check that over the same 50 seeds (111 to 160).
Outputs:
  results/exp3_per_seed.csv
  results/exp3_summary.csv
"""
from pathlib import Path

import pandas as pd

from common import BASE_SEED, MODEL_NAMES, fit_and_evaluate, load_data

N_SEEDS = 50
TEST_SIZES = {"60:40": 0.40, "70:30": 0.30, "80:20": 0.20}
RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ["accuracy", "sensitivity", "f1", "auc"]


def main():
    df = load_data()
    rows = []
    for ratio, test_size in TEST_SIZES.items():
        for seed in range(BASE_SEED, BASE_SEED + N_SEEDS):
            res = fit_and_evaluate(df, seed, test_size=test_size,
                                   include_extra=False, models_only=MODEL_NAMES)
            for name in MODEL_NAMES:
                rows.append({"ratio": ratio, "seed": seed, "model": name, **res[name]})
        print(f"{ratio} done", flush=True)

    per_seed = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    per_seed.round(6).to_csv(RESULTS / "exp3_per_seed.csv", index=False)

    summary_rows = []
    for ratio in TEST_SIZES:
        for name in MODEL_NAMES:
            sub = per_seed[(per_seed["ratio"] == ratio) & (per_seed["model"] == name)]
            row = {"ratio": ratio, "model": name}
            for m in METRICS:
                row[f"{m}_mean"] = round(sub[m].mean(), 4)
                row[f"{m}_sd"] = round(sub[m].std(ddof=1), 4)
            summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(RESULTS / "exp3_summary.csv", index=False)
    print(summary[["ratio", "model", "accuracy_mean", "accuracy_sd", "auc_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()
