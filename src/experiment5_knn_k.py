"""Experiment 5: kNN with k = 10 (paper) vs. k tuned on the training set.

The authors' R script tunes k over 1:70 with 10-fold CV repeated 3 times, on
the training set. Its tuning metric is "Rsquared", which is a regression
measure, so for a 0/1 outcome we tune on accuracy instead.

For each seed (111 to 160) we tune k on the TRAINING set only, then test that
k. The k = 10 test results come from Experiment 2 (same seeds, same split).

Outputs:
  results/exp5_knn_tuned.csv     one row per seed: chosen k, test metrics
  results/exp5_comparison.csv    k = 10 vs. tuned k, mean and SD
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

from common import BASE_SEED, metrics, load_data, split_and_scale

N_SEEDS = 50
K_GRID = list(range(1, 71))  # same range as tuneGrid = data.frame(k = 1:70)
RESULTS = Path(__file__).resolve().parents[1] / "results"
METRICS = ["accuracy", "sensitivity", "f1", "auc"]


def main():
    df = load_data()
    rows = []
    for seed in range(BASE_SEED, BASE_SEED + N_SEEDS):
        X_train, X_test, y_train, y_test = split_and_scale(df, seed)
        cv = RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=seed)
        search = GridSearchCV(KNeighborsClassifier(), {"n_neighbors": K_GRID},
                              cv=cv, scoring="accuracy", n_jobs=1)
        search.fit(X_train, y_train)
        k = search.best_params_["n_neighbors"]
        model = KNeighborsClassifier(n_neighbors=k).fit(X_train, y_train)
        score = model.predict_proba(X_test)[:, 1]
        rows.append({"seed": seed, "chosen_k": k,
                     **metrics(y_test, model.predict(X_test), score)})
        print(f"seed {seed}: k={k}", flush=True)

    tuned = pd.DataFrame(rows)
    RESULTS.mkdir(exist_ok=True)
    tuned.round(6).to_csv(RESULTS / "exp5_knn_tuned.csv", index=False)

    fixed = pd.read_csv(RESULTS / "exp2_per_seed.csv")
    fixed = fixed[fixed["model"] == "kNN"].set_index("seed")
    tuned_i = tuned.set_index("seed")

    out = []
    for label, frame in [("k = 10 (paper)", fixed), ("k tuned on training set", tuned_i)]:
        row = {"setting": label}
        for m in METRICS:
            row[f"{m}_mean"] = round(frame[m].mean(), 4)
            row[f"{m}_sd"] = round(frame[m].std(ddof=1), 4)
        out.append(row)
    comp = pd.DataFrame(out)
    comp.to_csv(RESULTS / "exp5_comparison.csv", index=False)

    print("chosen k distribution:", tuned["chosen_k"].value_counts().sort_index().to_dict())
    print(comp.to_string(index=False))


if __name__ == "__main__":
    main()
