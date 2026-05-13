"""
Pipeline для multiclass классификации.
Содержит:
  - вычисление мета-признаков
  - rule-based разметку проблем
  - обучение мета-модели

Поддерживаемые проблемы (5 меток):
  1. overfitting           — большой gap между train и test accuracy
  2. underfitting          — низкий train_score
  3. severe_class_imbalance — есть класс с recall < 0.4
  4. low_macro_f1          — общая макро-F1 ниже порога
  5. poor_minority_class   — F1 худшего класса сильно ниже среднего
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                              precision_score, recall_score, f1_score,
                              roc_auc_score, classification_report)


# ── мета-признаки ────────────────────────────────────────────────────────────
META_FEATURES_MC = [
    "accuracy", "balanced_accuracy",
    "macro_precision", "macro_recall", "macro_f1",
    "micro_f1", "weighted_f1", "macro_roc_auc",
    "train_score", "test_score", "train_test_gap",
    "min_class_recall", "max_class_recall", "class_recall_std",
    "min_class_f1", "max_class_f1", "class_f1_std",
    "num_classes", "imbalance_ratio",
    "dataset_size", "num_features",
]

LABEL_COLS_MC = [
    "overfitting", "underfitting", "severe_class_imbalance",
    "low_macro_f1", "poor_minority_class",
]


def compute_metrics_mc(y_train, y_train_pred, y_test, y_test_pred,
                        y_test_proba=None, dataset_size=None,
                        num_features=None):
    """Считает все метрики и мета-признаки для multiclass модели."""
    classes = np.unique(np.concatenate([y_train, y_test]))
    n_classes = len(classes)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    bal_acc = balanced_accuracy_score(y_test, y_test_pred)

    macro_p = precision_score(y_test, y_test_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_test, y_test_pred, average="macro", zero_division=0)
    macro_f = f1_score(y_test, y_test_pred, average="macro", zero_division=0)
    micro_f = f1_score(y_test, y_test_pred, average="micro", zero_division=0)
    weighted_f = f1_score(y_test, y_test_pred, average="weighted", zero_division=0)

    # ROC-AUC OvR (если есть вероятности)
    macro_roc = 0.5
    if y_test_proba is not None and y_test_proba.shape[1] == n_classes:
        try:
            macro_roc = roc_auc_score(y_test, y_test_proba,
                                       multi_class="ovr", average="macro")
        except Exception:
            macro_roc = 0.5

    per_class_recall = recall_score(y_test, y_test_pred, average=None,
                                      labels=classes, zero_division=0)
    per_class_f1 = f1_score(y_test, y_test_pred, average=None,
                              labels=classes, zero_division=0)

    # Imbalance ratio: размер минимального класса / размер максимального
    train_counts = pd.Series(y_train).value_counts()
    imbalance_ratio = float(train_counts.min() / train_counts.max())

    return {
        "accuracy": float(test_acc),
        "balanced_accuracy": float(bal_acc),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f),
        "micro_f1": float(micro_f),
        "weighted_f1": float(weighted_f),
        "macro_roc_auc": float(macro_roc),
        "train_score": float(train_acc),
        "test_score": float(test_acc),
        "train_test_gap": float(train_acc - test_acc),
        "min_class_recall": float(per_class_recall.min()),
        "max_class_recall": float(per_class_recall.max()),
        "class_recall_std": float(per_class_recall.std()),
        "min_class_f1": float(per_class_f1.min()),
        "max_class_f1": float(per_class_f1.max()),
        "class_f1_std": float(per_class_f1.std()),
        "num_classes": float(n_classes),
        "imbalance_ratio": imbalance_ratio,
        "dataset_size": float(dataset_size or len(y_train) + len(y_test)),
        "num_features": float(num_features or 0),
    }


# ── rule-based разметка ──────────────────────────────────────────────────────
def label_problems_mc(meta: dict,
                      thr_overfit=0.10,
                      thr_underfit=0.55,
                      thr_imbalance_recall=0.40,
                      thr_low_macro=0.60,
                      thr_minority_gap=0.20):
    """Возвращает 5 бинарных меток по правилам."""
    overfit = int(meta["train_test_gap"] > thr_overfit)
    underfit = int(meta["train_score"] < thr_underfit)
    imb = int(meta["min_class_recall"] < thr_imbalance_recall)
    low_macro = int(meta["macro_f1"] < thr_low_macro)
    poor_minority = int(meta["max_class_f1"] - meta["min_class_f1"] > thr_minority_gap)
    return {
        "overfitting": overfit,
        "underfitting": underfit,
        "severe_class_imbalance": imb,
        "low_macro_f1": low_macro,
        "poor_minority_class": poor_minority,
    }


# ── описание проблем (на русском, для UI/LLM) ────────────────────────────────
PROBLEM_INFO_MC = {
    "overfitting": {
        "description": "Большой разрыв между обучением и тестом: модель переобучилась.",
        "recommendation": "Регуляризация, уменьшение глубины, увеличение данных или кросс-валидация.",
    },
    "underfitting": {
        "description": "Низкая accuracy на обучающей выборке: модель не уловила паттерны.",
        "recommendation": "Увеличьте сложность модели (больше деревьев/слоёв), проверьте признаки, убавьте регуляризацию.",
    },
    "severe_class_imbalance": {
        "description": "Хотя бы один класс имеет recall ниже 0.4 — модель его плохо распознаёт.",
        "recommendation": "Используйте class_weight='balanced', SMOTE, или соберите больше данных по миноритарным классам.",
    },
    "low_macro_f1": {
        "description": "Macro F1 ниже порога: общее качество классификации недостаточное.",
        "recommendation": "Подберите гиперпараметры, добавьте признаки, попробуйте другую архитектуру.",
    },
    "poor_minority_class": {
        "description": "Сильный разрыв между F1 лучшего и худшего класса — несбалансированное качество.",
        "recommendation": "Анализ ошибок по худшему классу, специальный сэмплинг, обучение с весами.",
    },
}
