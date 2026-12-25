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
| SVM kernel and C | Library defaults: RBF kernel, C = 1 | Paper silent (user decision) |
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

## Open questions

- Does the paper's kNN result depend on k = 10 being chosen before or after seeing test results? (Not stated.)
- Does the R cross-check need the same packages as the paper, and do they install on Windows?
