"""Shared pieces for all experiments: split, scaling, models, metrics.

Settings follow docs/pipeline_spec.md. Where the paper is silent, the choice is
recorded there.
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_check import load_cleveland

BASE_SEED = 111
TEST_SIZE = 0.30
CONTINUOUS = ["trestbps", "chol", "thalach", "oldpeak"]
MODEL_NAMES = ["Logistic regression", "Decision tree", "Random forest",
               "SVM", "kNN", "Neural network"]
# Extra row: plain sklearn SVC on the same features, without standardising
# every column. Reported as a sensitivity check, not as the main SVM.
EXTRA_NAMES = ["SVM (sklearn default, unscaled)"]
N_RESTARTS = 10  # neural-network random starts; best chosen by TRAINING loss

# Paper's Table 2 values: accuracy, sensitivity, F1, AUC
PAPER_TABLE2 = {
    "Logistic regression": (0.8764, 0.8000, 0.8786, 0.883),
    "Decision tree": (0.7978, 0.7447, 0.7970, 0.801),
    "Random forest": (0.8764, 0.8261, 0.8751, 0.880),
    "SVM": (0.8652, 0.7959, 0.8662, 0.871),
    "kNN": (0.8427, 0.7872, 0.8419, 0.847),
    "Neural network": (0.9303, 0.9380, 0.8984, 0.796),
}


def load_data():
    return load_cleveland()


def split_and_scale(df, seed, test_size=TEST_SIZE, leaky=False):
    """Stratified split. Default: scaling is fitted on the training set only.

    leaky=True reproduces the authors' order: the four continuous columns are
    scaled on the FULL dataset before splitting (Experiment 4 only).
    """
    X = df.drop(columns=["hd"]).copy()
    y = df["hd"]
    if leaky:
        X[CONTINUOUS] = StandardScaler().fit_transform(X[CONTINUOUS])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    if leaky:
        return X_train, X_test, y_train, y_test
    scaler = StandardScaler().fit(X_train[CONTINUOUS])
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[CONTINUOUS] = scaler.transform(X_train[CONTINUOUS])
    X_test[CONTINUOUS] = scaler.transform(X_test[CONTINUOUS])
    return X_train, X_test, y_train, y_test


def build_models(seed):
    """Paper's settings where stated; defaults of the authors' R packages otherwise.

    The SVM is standardised over ALL columns, because R's svm() (e1071) scales
    by default and the authors called it with default arguments.
    """
    return {
        # R glm() = unpenalised logistic regression
        "Logistic regression": LogisticRegression(alpha=0, max_iter=1000),
        # minsplit = 20 (R rpart); sklearn's min_samples_split is the closest match
        "Decision tree": DecisionTreeClassifier(min_samples_split=20, random_state=seed),
        # ntree = 500
        "Random forest": RandomForestClassifier(n_estimators=500, random_state=seed),
        # e1071::svm defaults: radial kernel, cost = 1, gamma = 1/ncol, scale = TRUE
        "SVM": make_pipeline(StandardScaler(),
                             SVC(kernel="rbf", C=1.0, gamma=1.0 / 13, random_state=seed)),
        # k = 10 (paper), not the tuned k in the authors' code
        "kNN": KNeighborsClassifier(n_neighbors=10),
        # hidden = 3. Trained with restarts in fit_neural_network(); the paper's
        # "threshold 0.05" is R neuralnet's convergence threshold, not a cut-off.
        "Neural network": None,
    }


def build_extra_models(seed):
    return {
        "SVM (sklearn default, unscaled)": SVC(random_state=seed),
    }


def fit_neural_network(X, y, seed):
    """Best of N_RESTARTS random starts, chosen by TRAINING log-loss only.

    With 3 hidden units, lbfgs often stops at the majority-class answer.
    Restarts avoid that; the test set is never used for selection.
    """
    best, best_loss = None, np.inf
    for r in range(N_RESTARTS):
        net = MLPClassifier(hidden_layer_sizes=(3,), solver="lbfgs",
                            max_iter=5000, random_state=seed * 100 + r)
        net.fit(X, y)
        if net.loss_ < best_loss:
            best, best_loss = net, net.loss_
    return best


def scores_for(model, X):
    """Continuous score for AUC: probability if available, else decision function."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def metrics(y_true, y_pred, y_score):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "sensitivity": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "auc": roc_auc_score(y_true, y_score),
    }


def fit_and_evaluate(df, seed, test_size=TEST_SIZE, leaky=False, include_extra=True,
                     models_only=None):
    """Run the models on one split. Returns {model_name: metrics dict}.

    models_only: optional list of main model names to run (saves time).
    """
    X_train, X_test, y_train, y_test = split_and_scale(df, seed, test_size, leaky)
    out = {}
    for name, model in build_models(seed).items():
        if models_only is not None and name not in models_only:
            continue
        if name == "Neural network":
            model = fit_neural_network(X_train, y_train, seed)
        else:
            model.fit(X_train, y_train)
        out[name] = metrics(y_test, model.predict(X_test), scores_for(model, X_test))
    if include_extra:
        for name, model in build_extra_models(seed).items():
            model.fit(X_train, y_train)
            out[name] = metrics(y_test, model.predict(X_test), scores_for(model, X_test))
    return out
