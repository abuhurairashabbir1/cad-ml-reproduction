# Reproduction: Akella & Akella (2021), machine learning for coronary artery disease

Paper: Akella A., Akella S. "Machine Learning Algorithms for Predicting Coronary Artery Disease: Efforts Toward an Open Source Solution." *Future Science OA* 7(6), FSO698 (2021). DOI: [10.2144/fsoa-2020-0206](https://doi.org/10.2144/fsoa-2020-0206). Licence: CC BY 4.0.

Authors' code: https://github.com/aa54/CAD_1 (R).

**Team (ML Semester Project FA26, Group XX):** Abu Huraira, Mohsin Ali, Ahtisham Manzoor.

This repository reimplements the paper's six classifiers in Python and tests its results on the UCI Cleveland heart-disease data. It is a course reproduction study, not a peer-reviewed publication.

## Summary of findings

- Our 50-seed means are below the paper's single-split values for all six models. The neural network shows the largest gap (0.823 vs. 0.930).
- The split ratio (60:40, 70:30, 80:20) does not change the results. This matches the paper.
- The authors' scaling order (scaling before the split) changes the results by at most 0.002 accuracy here, so the test-set leak in their code has almost no effect.
- Tuning k for kNN does not change accuracy. The paper's k = 10 is as good as the tuned value.

Details, including every decision and deviation, are in [`docs/pipeline_spec.md`](docs/pipeline_spec.md).

## Setup

Python 3.12 is used. Install with a virtual environment:

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data

UCI Heart Disease, Cleveland subset (`processed.cleveland.data`), 303 rows.
Download: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data

Save the file to `data/raw/processed.cleveland.data`. It is not committed to this repository.

Check the preprocessing:

```
python src/data_check.py
```

Expected: 303 raw rows, 6 dropped for missing values, 297 remaining. Class counts are 160 (no disease) and 137 (disease).

## Running the experiments

Run everything and save logs to `results/logs/` (Git Bash):

```
bash run_all.sh
```

Or run one experiment at a time from `src/`:

| Script | What it tests | Output |
|---|---|---|
| `baseline_logreg.py` | Logistic regression on seed 111 | console only |
| `experiment1_main.py` | All six models on one split (seed 111), against the paper's Table 2 | `results/exp1_single_split.csv` |
| `experiment2_repeated.py` | All six models over 50 seeds (111–160) | `results/exp2_summary.csv`, `exp2_per_seed.csv` |
| `experiment3_split_ratio.py` | 60:40, 70:30 and 80:20 splits, 50 seeds | `results/exp3_summary.csv`, `exp3_per_seed.csv` |
| `experiment4_scaling_leakage.py` | Scaling before vs. after the split, 50 seeds | `results/exp4_comparison.csv`, `exp4_leaky_per_seed.csv` |
| `experiment5_knn_k.py` | kNN with k = 10 vs. k tuned on the training set, 50 seeds | `results/exp5_comparison.csv`, `exp5_knn_tuned.csv` |

Run time is about 15 minutes on a laptop CPU. No GPU is needed.

## Results

### Experiment 1: single split (seed 111), accuracy

| Model | Paper | Ours |
|---|---|---|
| Logistic regression | 0.8764 | 0.7889 |
| Decision tree | 0.7978 | 0.7667 |
| Random forest | 0.8764 | 0.8556 |
| SVM | 0.8652 | 0.8111 |
| kNN | 0.8427 | 0.8222 |
| Neural network | 0.9303 | 0.7667 |

### Experiment 2: 50 seeds, mean ± SD

| Model | Accuracy | Sensitivity | F1 | AUC | Paper accuracy |
|---|---|---|---|---|---|
| Logistic regression | 0.834 ± 0.037 | 0.794 ± 0.062 | 0.816 ± 0.042 | 0.900 ± 0.030 | 0.8764 |
| Decision tree | 0.765 ± 0.048 | 0.714 ± 0.077 | 0.738 ± 0.054 | 0.824 ± 0.044 | 0.7978 |
| Random forest | 0.822 ± 0.032 | 0.768 ± 0.059 | 0.801 ± 0.038 | 0.903 ± 0.027 | 0.8764 |
| SVM | 0.830 ± 0.034 | 0.771 ± 0.064 | 0.808 ± 0.042 | 0.900 ± 0.030 | 0.8652 |
| kNN (k = 10) | 0.770 ± 0.036 | 0.672 ± 0.064 | 0.730 ± 0.047 | 0.857 ± 0.031 | 0.8427 |
| Neural network | 0.823 ± 0.039 | 0.789 ± 0.066 | 0.806 ± 0.043 | 0.892 ± 0.032 | 0.9303 |

### Experiment 3: split ratio, accuracy (50 seeds)

| Model | 60:40 | 70:30 | 80:20 |
|---|---|---|---|
| Logistic regression | 0.832 | 0.834 | 0.833 |
| Decision tree | 0.773 | 0.765 | 0.757 |
| Random forest | 0.824 | 0.822 | 0.823 |
| SVM | 0.832 | 0.830 | 0.830 |
| kNN | 0.768 | 0.770 | 0.776 |
| Neural network | 0.820 | 0.823 | 0.820 |

### Experiment 4: scaling before vs. after the split

Mean change in accuracy when the authors' order is used (50 seeds): between −0.002 and 0.000 for every model. The neural network has the largest per-seed spread (−0.002 ± 0.025).

### Experiment 5: kNN, k = 10 vs. tuned k

| Setting | Accuracy | AUC |
|---|---|---|
| k = 10 (paper) | 0.770 ± 0.036 | 0.857 ± 0.031 |
| k tuned on training set | 0.769 ± 0.036 | 0.835 ± 0.050 |

Chosen k ranged from 1 to 13 (median 5) across seeds.

## Deviations from the authors' code

1. **Scaling** is fitted on the training set only. The authors' script scales the full dataset before splitting. Experiment 4 measures the effect of this.
2. **kNN** uses k = 10, as stated in the paper. The authors' script tunes k over 1–70 with a regression metric (Rsquared).
3. **Neural network** uses 10 random starts per split, and the start with the lowest training loss is kept. With 3 hidden units, lbfgs often stops at the majority-class answer.
4. **SVM** uses the standardised RBF setting from R's `e1071::svm` defaults. A plain sklearn SVC is reported as an extra row.
5. **Logistic regression** is unpenalised, matching R's `glm()`.
6. **AUC** is computed from predicted probabilities (or decision scores). The authors computed the SVM's AUC from predicted labels.

## Limitations

- The R cross-check (running the authors' script on this machine) has not been done.
- The paper's single-split results are at the upper end of the range we see across seeds.
- The neural network's random starts sometimes report lbfgs non-convergence. The best restart is chosen by training loss, so these warnings do not affect the reported model.
- Several decisions were made after seeing Experiment 1's test results (the SVM scaling and the neural-network restarts). Each change is justified by the authors' code or by a training-set check, not by test scores, but the report should say so.

## Repository layout

```
src/        data_check.py, common.py, baseline_logreg.py, experiment1–5 scripts
results/    CSV outputs and logs/ (console output for each experiment)
docs/       pipeline_spec.md (every choice and deviation)
data/raw/   dataset (not committed; see Data)
run_all.sh  runs every experiment and saves logs
```
