"""Experiment 1: main reproduction on a single split (seed 111).

Compares our six models with the paper's Table 2.
Output: results/exp1_single_split.csv
"""
import pandas as pd

from pathlib import Path

from common import (BASE_SEED, EXTRA_NAMES, MODEL_NAMES, PAPER_TABLE2,
                    fit_and_evaluate, load_data)

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    df = load_data()
    res = fit_and_evaluate(df, BASE_SEED)
    rows = []
    for name in MODEL_NAMES:
        ours = res[name]
        paper = PAPER_TABLE2[name]
        rows.append({
            "model": name,
            "acc_paper": paper[0], "acc_ours": round(ours["accuracy"], 4),
            "sens_paper": paper[1], "sens_ours": round(ours["sensitivity"], 4),
            "f1_paper": paper[2], "f1_ours": round(ours["f1"], 4),
            "auc_paper": paper[3], "auc_ours": round(ours["auc"], 4),
        })
    for name in EXTRA_NAMES:
        ours = res[name]
        rows.append({
            "model": name,
            "acc_paper": None, "acc_ours": round(ours["accuracy"], 4),
            "sens_paper": None, "sens_ours": round(ours["sensitivity"], 4),
            "f1_paper": None, "f1_ours": round(ours["f1"], 4),
            "auc_paper": None, "auc_ours": round(ours["auc"], 4),
        })
    table = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / "exp1_single_split.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
