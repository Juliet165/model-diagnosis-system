# META-ML: Model Diagnosis System

Automated quality diagnosis of machine-learning classification models based on metrics, confusion matrix and dataset characteristics.

The system combines three approaches:
- **Rule-based** — deterministic threshold checks (overfitting gap, low precision/recall, etc.)
- **Meta-ML** — a LightGBM multi-label classifier trained on meta-features from 180+ base models
- **LLM interpretation** — template-based natural-language reports with recommendations

## Project Structure

```
├── src/                        # Core library
│   ├── data_preparation.py     # Dataset loading & preprocessing
│   ├── base_models.py          # Base model training (LR, RF, GB, LGBM)
│   ├── feature_engineering.py  # 23 meta-feature extraction
│   ├── labeling.py             # Rule-based label generation
│   ├── meta_model.py           # Meta-model training & inference
│   └── evaluation.py           # Evaluation utilities
├── train_all_datasets.py       # Full training pipeline (9 datasets)
├── experiments.py              # Experimental validation (8 stages)
├── diagnose.py                 # CLI tool for single-model diagnosis
├── main.py                     # Alternative pipeline entry point
├── data/raw/                   # Raw CSV datasets (not tracked by git)
├── models/                     # Saved meta-model (not tracked by git)
├── results/                    # Experiment outputs
│   └── experiments/            # Plots, CSVs, JSON from experiments.py
└── requirements.txt
```

## Quick Start

### 1. Install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Add datasets

Place CSV files into `data/raw/`. The following datasets were used in the thesis:

| Dataset | Target column | Source |
|---------|--------------|--------|
| Breast Cancer | `target` | sklearn |
| Heart Disease | `target` | Kaggle |
| Diabetes | `Outcome` | Kaggle |
| Wine Quality | `quality` | Kaggle |
| UCI Credit Card | `default.payment.next.month` | UCI |
| Bank Marketing | `deposit` | UCI |
| Mushrooms | `class` | UCI |
| Telco Churn | `Churn` | Kaggle |
| Adult Income | `income` | UCI |

### 3. Train the meta-model

```bash
python3 train_all_datasets.py
```

This will:
1. Preprocess all 9 datasets
2. Train ~20 base models per dataset (180 total)
3. Extract 23 meta-features per model
4. Generate rule-based labels (5 problem types)
5. Train a LightGBM multi-label meta-model
6. Save the model to `models/meta_model.pkl`

### 4. Run experiments

```bash
python3 experiments.py
```

Runs 8 experimental stages: validation on new datasets, RB vs ML comparison, feature importance, ablation study, edge cases, LLM integration, end-to-end demos, and limitations analysis.

### 5. Diagnose a single model

```bash
python3 diagnose.py \
  --accuracy 0.85 --precision 0.80 --recall 0.75 --f1 0.77 --roc-auc 0.88 \
  --train-score 0.95 --test-score 0.85 \
  --tp 150 --tn 180 --fp 20 --fn 50 \
  --dataset-size 400 --num-features 20 --imbalance-ratio 0.4
```

## Meta-Features (23)

| Group | Features |
|-------|----------|
| Model metrics | accuracy, precision, recall, f1_score, roc_auc |
| Training behavior | train_score, test_score, train_test_gap |
| Normalized | f1_vs_baseline, accuracy_vs_baseline |
| Error characteristics | fp_rate, fn_rate, TP, TN, FP, FN, specificity, balanced_accuracy, precision_recall_gap, fp_fn_ratio |
| Dataset properties | dataset_size, num_features, imbalance_ratio |

## Detected Problems

| Label | Description | Rule threshold |
|-------|-------------|---------------|
| `overfitting` | Train-test gap too large | train − test > 0.1 |
| `underfitting` | Model fails to learn | train_score < 0.6 |
| `class_imbalance_issue` | Poor minority-class recall | recall < 0.6 |
| `low_precision` | Too many false positives | precision < 0.6 |
| `low_recall` | Too many false negatives | recall < 0.6 |

## Results

- **Overall Accuracy:** 0.972
- **Macro F1:** 0.989
- **Micro F1:** 0.992

## Tech Stack

- Python 3.8+
- scikit-learn
- LightGBM
- pandas, NumPy, matplotlib

## License

This project was developed as a diploma thesis at BSU FAMCS (2026).
