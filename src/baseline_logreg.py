"""Baseline: logistic regression ("generalized linear model" in the paper).

Settings:
  - Stratified 70/30 split, random_state = 111 (authors' seed from uci_cleveland_cda.R)
  - Four continuous variables scaled using the TRAINING set only
  - No regularisation (C = inf), to match R's glm() (binomial family)
  - Positive class = disease (hd = 1)
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from data_check import load_cleveland

SEED = 111
CONTINUOUS = ["trestbps", "chol", "thalach", "oldpeak"]


def split_and_scale(df, seed=SEED):
    X = df.drop(columns=["hd"])
    y = df["hd"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=seed
    )
    scaler = StandardScaler().fit(X_train[CONTINUOUS])
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[CONTINUOUS] = scaler.transform(X_train[CONTINUOUS])
    X_test[CONTINUOUS] = scaler.transform(X_test[CONTINUOUS])
    return X_train, X_test, y_train, y_test


def metrics(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_score),
    }


def run(seed=SEED):
    df = load_cleveland()
    X_train, X_test, y_train, y_test = split_and_scale(df, seed)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")
    model = LogisticRegression(C=np.inf, max_iter=1000)  # C=inf -> no regularisation
    model.fit(X_train, y_train)
    res = metrics(y_test, model.predict(X_test), model.predict_proba(X_test)[:, 1])
    for k, v in res.items():
        print(f"{k:12s} {v:.4f}")
    return res


if __name__ == "__main__":
    run()
