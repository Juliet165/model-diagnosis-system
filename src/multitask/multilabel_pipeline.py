"""
Pipeline для Multilabel классификации.

5 проблем:
  1. overfitting           — gap по micro_f1 между train и test
  2. underfitting          — низкий train_micro_f1
  3. low_exact_match       — низкая subset accuracy
  4. label_imbalance       — большой std частот меток
  5. weak_minority_labels  — F1 худшей метки сильно ниже среднего
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import (hamming_loss, f1_score, precision_score,
                              recall_score, accuracy_score)


META_FEATURES_ML = [
    "hamming_loss", "exact_match",
    "micro_f1", "macro_f1", "weighted_f1",
    "micro_precision", "macro_precision",
    "micro_recall", "macro_recall",
    "train_micro_f1", "test_micro_f1", "train_test_gap",
    "label_cardinality", "label_density",
    "min_per_label_f1", "max_per_label_f1", "per_label_f1_std",
    "mean_label_freq", "label_freq_std",
    "num_labels", "dataset_size", "num_features",
]

LABEL_COLS_ML = [
    "overfitting", "underfitting", "low_exact_match",
    "label_imbalance", "weak_minority_labels",
]


def compute_metrics_ml(Y_train, Y_train_pred, Y_test, Y_test_pred,
                        dataset_size=None, num_features=None):
    """Y_*: матрицы 0/1 формы (n_samples, n_labels)."""
    Y_train = np.asarray(Y_train); Y_test = np.asarray(Y_test)
    Y_train_pred = np.asarray(Y_train_pred); Y_test_pred = np.asarray(Y_test_pred)
    n_labels = Y_test.shape[1]

    train_micro = f1_score(Y_train, Y_train_pred, average="micro", zero_division=0)
    test_micro = f1_score(Y_test, Y_test_pred, average="micro", zero_division=0)

    macro_f = f1_score(Y_test, Y_test_pred, average="macro", zero_division=0)
    weighted_f = f1_score(Y_test, Y_test_pred, average="weighted", zero_division=0)
    micro_p = precision_score(Y_test, Y_test_pred, average="micro", zero_division=0)
    macro_p = precision_score(Y_test, Y_test_pred, average="macro", zero_division=0)
    micro_r = recall_score(Y_test, Y_test_pred, average="micro", zero_division=0)
    macro_r = recall_score(Y_test, Y_test_pred, average="macro", zero_division=0)

    h_loss = hamming_loss(Y_test, Y_test_pred)
    exact = accuracy_score(Y_test, Y_test_pred)  # subset accuracy

    per_label_f1 = f1_score(Y_test, Y_test_pred, average=None, zero_division=0)
    label_freq = Y_train.mean(axis=0)
    label_card = Y_test.sum(axis=1).mean()  # среднее число активных меток на пример

    return {
        "hamming_loss": float(h_loss),
        "exact_match": float(exact),
        "micro_f1": float(test_micro),
        "macro_f1": float(macro_f),
        "weighted_f1": float(weighted_f),
        "micro_precision": float(micro_p),
        "macro_precision": float(macro_p),
        "micro_recall": float(micro_r),
        "macro_recall": float(macro_r),
        "train_micro_f1": float(train_micro),
        "test_micro_f1": float(test_micro),
        "train_test_gap": float(train_micro - test_micro),
        "label_cardinality": float(label_card),
        "label_density": float(label_card / n_labels) if n_labels else 0.0,
        "min_per_label_f1": float(per_label_f1.min()),
        "max_per_label_f1": float(per_label_f1.max()),
        "per_label_f1_std": float(per_label_f1.std()),
        "mean_label_freq": float(label_freq.mean()),
        "label_freq_std": float(label_freq.std()),
        "num_labels": float(n_labels),
        "dataset_size": float(dataset_size or len(Y_train) + len(Y_test)),
        "num_features": float(num_features or 0),
    }


def label_problems_ml(meta: dict,
                       thr_overfit=0.10,
                       thr_underfit_train=0.55,
                       thr_low_exact=0.40,
                       thr_label_freq_std=0.18,
                       thr_minority_gap=0.25):
    overfit = int(meta["train_test_gap"] > thr_overfit)
    underfit = int(meta["train_micro_f1"] < thr_underfit_train)
    low_exact = int(meta["exact_match"] < thr_low_exact)
    imb = int(meta["label_freq_std"] > thr_label_freq_std)
    minority = int(meta["max_per_label_f1"] - meta["min_per_label_f1"] > thr_minority_gap)
    return {
        "overfitting": overfit,
        "underfitting": underfit,
        "low_exact_match": low_exact,
        "label_imbalance": imb,
        "weak_minority_labels": minority,
    }


PROBLEM_INFO_ML = {
    "overfitting": {
        "description": "Большой разрыв micro F1 между train и test — модель запомнила метки обучающей выборки.",
        "recommendation": "Регуляризация по каждой метке, кросс-валидация, увеличение данных, Label Powerset → Binary Relevance.",
    },
    "underfitting": {
        "description": "Низкий train micro F1 — модель не справляется даже на обучающих данных.",
        "recommendation": "Увеличьте сложность модели, попробуйте Classifier Chains, добавьте признаки.",
    },
    "low_exact_match": {
        "description": "Низкая subset accuracy — модель почти никогда не угадывает весь набор меток целиком.",
        "recommendation": "Используйте Classifier Chains для учёта зависимостей между метками, проверьте калибровку порогов.",
    },
    "label_imbalance": {
        "description": "Метки сильно отличаются по частоте — редкие метки не получают достаточно сигнала.",
        "recommendation": "Балансировка по меткам (label-wise class weights), threshold tuning per label, фокальный loss.",
    },
    "weak_minority_labels": {
        "description": "F1 худшей метки сильно ниже лучшей — несбалансированное качество распознавания меток.",
        "recommendation": "Пер-метковые пороги, oversampling редких меток, MultiLabel-SMOTE, label-wise focal loss.",
    },
}
