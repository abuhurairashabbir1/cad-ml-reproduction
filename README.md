# Reproduction: Akella & Akella (2021), ML for coronary artery disease

Paper: Akella A., Akella S. "Machine Learning Algorithms for Predicting Coronary Artery Disease: Efforts Toward an Open Source Solution." *Future Science OA* 7(6), FSO698 (2021). DOI: 10.2144/fsoa-2020-0206

Status: setup and data check only. No model has been reproduced yet.

## Setup

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Data

UCI Heart Disease, Cleveland subset (`processed.cleveland.data`), 303 rows.
Download: https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data
Save it to `data/raw/processed.cleveland.data`.

Run the check:

```
python src/data_check.py
```

Expected output: 303 raw rows, 6 dropped, 297 remaining, class counts 160 / 137.
