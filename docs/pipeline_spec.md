# Pipeline specification: Akella & Akella (2021)

Source: Akella A., Akella S. *Future Science OA* 7(6), FSO698, DOI 10.2144/fsoa-2020-0206.
Code cross-checked: https://github.com/aa54/CAD_1 (file `uci_cleveland_cda.R`).

Each row is one implementation decision. **Stated** means the paper says it. **Missing** means the paper does not say it. **Code differs** means the authors' R script does something else.

## Data

| Item | Paper | Authors' code | Status |
|---|---|---|---|
| Dataset | UCI Cleveland, 303 patients, 14 variables | Same file, `processed.cleveland.data` | Stated |
| Rows dropped | 6 rows with missing values, leaving 297 | Drops rows with `?` in `ca` and `thal` | Stated |
| Target | `num` renamed to `hd`, binarised | `hd` = 1 if `num > 0` | Stated |
| Continuous variables normalised | Four: trestbps, chol, thalach, oldpeak | Same four, using `scale()` | Stated |
| Duplicate dataset | Statlog (Heart) must not be mixed in (footnote 23) | Not used | Stated |

## Split

| Item | Paper | Authors' code | Status |
|---|---|---|---|
| Ratio | 70/30 train/test | `createDataPartition(p = 0.7)` | Stated |
| Counts | 208 train, 87 test (sums to 295, not 297) | Not reported | **Inconsistent in paper** |
| Stratification | "Class-balanced" split | `createDataPartition` is stratified by class | Stated (wording only) |
| Other ratios | 60:40 and 80:20 tried; NN metrics unchanged | Not in code | Stated |
| Random seed | Not stated | `set.seed(111)` | **Missing in paper**, present in code |
| When normalisation happens | Not stated | Applied to the **full dataset before splitting** | **Code differs**: test-set information leaks into training |

**Decision for our reproduction:** fit the normalisation on the training set only, then apply it to the test set. Record this as a deliberate departure from the authors' code and report the effect if it changes results.

## Class imbalance

| Item | Paper | Authors' code | Status |
|---|---|---|---|
| SMOTE | Tried; gave 5–6% higher accuracy; rejected | Commented out | Stated (not used) |

## Models

| Model | Paper's name | Settings stated in paper | Settings in code | Status |
|---|---|---|---|---|
| Logistic regression | "Generalized linear model" (Table 2) | Not given | `caret` glm | Name stated; settings missing |
| Decision tree | Decision tree | minsplit = 20 | Not checked here | Stated (minsplit only) |
| Random forest | Random forest | ntree = 500 | `randomForest`, ntree = 500 | Stated |
| SVM | SVM | Kernel and parameters not stated | Not checked here | **Missing** |
| k-nearest neighbours | kNN | k = 10, repeats = 3 | `caret` repeated CV, k tuned over 1:70, metric Rsquared | **Code differs**: paper gives k = 10, code tunes k |
| Neural network | ANN | hidden = 3, threshold = 0.05 | `neuralnet`, hidden = 3, threshold = 0.05 | Stated |

**Decision for our reproduction:** use the paper's fixed values (k = 10 for kNN, and so on). Do not follow the tuning in the code. Note the tuning as a difference in the report.

## Metrics

| Item | Paper | Status |
|---|---|---|
| Accuracy, sensitivity, F1, AUC, mean | Table 2 | Stated |
| Which class is "positive" | Not stated (assumed disease = 1) | **Missing** |
| Number of runs | One split reported | Mean ± SD required by the brief, so we must add repeated runs |

## Known issues in the paper

1. 208 + 87 = 295, not 297.
2. "All six above 80%" conflicts with the decision tree (0.7978).
3. The abstract says the neural network is above 93%; the introduction says kNN is above 93%.
4. Table 2 bolds the neural network's AUC as best, but at 0.796 it is the lowest value in the column. Figure 2A shows about 0.85.

These do not block the reproduction. They go in the report under "discrepancies".

## Our reproduction plan (decisions)

1. Use the paper's stated settings wherever they exist.
2. Where the paper is silent, choose a default and record it in the table below.
3. Fit scaling on the training set only (see Split).
4. Run each model over multiple random seeds and report mean ± SD.

| Choice | Value we use | Reason |
|---|---|---|
| Random seed (base) | 111 (authors' value, from their R script) | Not in paper |
| Seeds for repeated runs | To be decided | Brief requires repeated runs |
| SVM kernel, C, gamma, scaling | e1071 defaults: RBF, C = 1, gamma = 1/13, all features standardised (revised; see below) | Paper silent; authors' R code uses default `svm()` |
| Logistic regression penalty | None (C = inf), matching R `glm()` | Paper silent on penalty |
| Neural network training details | Solver and max iterations to be set | Paper silent |
| Positive class | disease = 1 | Assumed from paper |

## Baseline result (logistic regression, seed 111, single split)

| Metric | Paper (Table 2) | Ours | Note |
|---|---|---|---|
| Accuracy | 0.8764 | 0.7889 | Single split, 90 test rows |
| Sensitivity | 0.8000 | 0.8095 | |
| F1 | 0.8786 | 0.7816 | |
| AUC | 0.883 | 0.9092 | |

Split sizes: ours are 207 train / 90 test. The paper reports 208 / 87. Our split uses scikit-learn's rounding (test = ceil(0.3 × 297) = 90), so the two splits cannot match exactly. One split is a weak comparison, which is why the brief requires repeated runs.

## Revisions after the first run

These came from checking Experiment 1 output, so the test metrics were visible when they were made. That is a limitation. Each change is justified by the authors' code or by a training-set diagnostic, not by which version scored higher on the test set. The report must say this plainly.

1. **SVM.** The first run used scikit-learn's SVC on the four continuous features only. It scored 0.678 accuracy, and 0.72 on the training data, so it underfit. The authors' R code calls `svm()` from e1071 with default arguments. That function standardises all features by default, with gamma = 1/ncol. We now use that setup as the main SVM. The plain version stays as an extra row, labelled "SVM (sklearn default, unscaled)".
2. **Neural network.** With 3 hidden units, lbfgs stopped at the majority-class answer (accuracy 0.541) in about half of random starts. This was confirmed on the training data. We now train 10 random starts per split and keep the one with the lowest training loss. The test set is not used for selection. The paper does not say how it handled this.
3. **Logistic regression** now uses `alpha = 0`, the non-deprecated form of "no penalty". The coefficients are identical to `C = inf`.
4. **Authors' AUC for the SVM** is computed from predicted labels (`roc(test_set$hd, as.numeric(svm_pred))`), not from scores. Our AUC uses scores. This is a further difference to note in the report.

## Experiment 1: single split, seed 111

Output: `results/exp1_single_split.csv`. Accuracy (paper vs. ours):

| Model | Paper | Ours |
|---|---|---|
| Logistic regression | 0.8764 | 0.7889 |
| Decision tree | 0.7978 | 0.7667 |
| Random forest | 0.8764 | 0.8556 |
| SVM | 0.8652 | 0.8111 |
| kNN | 0.8427 | 0.8222 |
| Neural network | 0.9303 | 0.7667 |
| SVM (sklearn default, unscaled) | n/a | 0.6778 |

## Experiment 2: repeated runs, 50 seeds (111–160)

Output: `results/exp2_summary.csv`, `results/exp2_per_seed.csv`. Mean ± SD over 50 seeds. Each seed gives a new stratified split and new model randomness.

| Model | Accuracy | Sensitivity | F1 | AUC | Paper accuracy |
|---|---|---|---|---|---|
| Logistic regression | 0.834 ± 0.037 | 0.794 ± 0.062 | 0.816 ± 0.042 | 0.900 ± 0.030 | 0.8764 |
| Decision tree | 0.765 ± 0.048 | 0.714 ± 0.077 | 0.738 ± 0.054 | 0.824 ± 0.044 | 0.7978 |
| Random forest | 0.822 ± 0.032 | 0.768 ± 0.059 | 0.801 ± 0.038 | 0.903 ± 0.027 | 0.8764 |
| SVM | 0.830 ± 0.034 | 0.771 ± 0.064 | 0.808 ± 0.042 | 0.900 ± 0.030 | 0.8652 |
| kNN | 0.770 ± 0.036 | 0.672 ± 0.064 | 0.730 ± 0.047 | 0.857 ± 0.031 | 0.8427 |
| Neural network | 0.823 ± 0.039 | 0.789 ± 0.066 | 0.806 ± 0.043 | 0.892 ± 0.032 | 0.9303 |
| SVM (sklearn default, unscaled) | 0.702 ± 0.044 | 0.684 ± 0.069 | 0.681 ± 0.045 | 0.792 ± 0.051 | n/a |

**Reading the result:** over 50 random splits, every model's mean accuracy is below the paper's single-split value. The gap is largest for the neural network (0.823 vs. 0.930), which is about 3 SD. The paper's numbers are at the upper end of what this method produces. A single split can look better than the average, which is the point of the repeated-run analysis.

**Warning to note:** lbfgs sometimes reports "failed to converge" for one of the restarts. The best restart is chosen by training loss, so the reported model is the best of the restarts that ran. The count of such warnings is not yet recorded.

## Open questions

- Does the paper's kNN result depend on k = 10 being chosen before or after seeing test results? (Not stated.)
- Does the R cross-check need the same packages as the paper, and do they install on Windows?
