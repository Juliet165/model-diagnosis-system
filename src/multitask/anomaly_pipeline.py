"""
Pipeline для детекции аномалий.

5 проблем:
  1. high_false_alarm_rate    — низкая precision@k (много ложных срабатываний)
  2. missed_anomalies         — низкая recall@k (пропущенные аномалии)
  3. poor_separation          — низкий AUC-ROC (модель не отличает аномалии)
  4. low_pr_auc               — низкий AUC-PR (особенно критично при дисбалансе)
  5. contamination_mismatch   — оценка contamination сильно отличается от реальной
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              roc_auc_score, average_precision_score)


META_FEATURES_AD = [
    "precision_at_k", "recall_at_k", "f1_at_k",
    "auc_roc", "auc_pr",
    "true_anomaly_rate", "estimated_contamination",
    "contamination_mismatch_abs",
    "score_separation",
    "top_k_density",
    "n_anomalies", "n_normal",
    "dataset_size", "num_features",
]

LABEL_COLS_AD = [
    "high_false_alarm_rate", "missed_anomalies",
    "poor_separation", "low_pr_auc", "contamination_mismatch",
]


def compute_metrics_ad(y_true, y_pred, y_score=None,
                        contamination_est=None, num_features=1):
    """
    y_true / y_pred — бинарные (1 = аномалия).
    y_score — анти-нормальный скор (выше → больше аномалия), используется для AUC.
    """
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    n = len(y_true)
    n_anomalies = int(y_true.sum())
    n_normal = n - n_anomalies
    true_rate = n_anomalies / n if n else 0.0

    p_at_k = float(precision_score(y_true, y_pred, zero_division=0))
    r_at_k = float(recall_score(y_true, y_pred, zero_division=0))
    f1_k = float(f1_score(y_true, y_pred, zero_division=0))

    if y_score is not None and len(np.unique(y_true)) > 1:
        try:
            auc_roc = float(roc_auc_score(y_true, y_score))
        except Exception:
            auc_roc = 0.5
        try:
            auc_pr = float(average_precision_score(y_true, y_score))
        except Exception:
            auc_pr = true_rate
        # разность среднего скора аномалий и нормальных
        s_an = np.asarray(y_score)[y_true == 1]
        s_no = np.asarray(y_score)[y_true == 0]
        if len(s_an) > 0 and len(s_no) > 0:
            denom = (s_no.std() + s_an.std()) / 2 + 1e-9
            score_sep = float((s_an.mean() - s_no.mean()) / denom)
        else:
            score_sep = 0.0
    else:
        auc_roc = 0.5
        auc_pr = true_rate
        score_sep = 0.0

    cont_est = contamination_est if contamination_est is not None else float(y_pred.mean())
    cont_mismatch = abs(cont_est - true_rate)

    # плотность аномалий в топ-K (если y_pred получен от threshold-based)
    top_k_density = float(y_true[y_pred == 1].mean()) if y_pred.sum() > 0 else 0.0

    return {
        "precision_at_k": p_at_k,
        "recall_at_k": r_at_k,
        "f1_at_k": f1_k,
        "auc_roc": auc_roc,
        "auc_pr": auc_pr,
        "true_anomaly_rate": float(true_rate),
        "estimated_contamination": float(cont_est),
        "contamination_mismatch_abs": float(cont_mismatch),
        "score_separation": float(score_sep),
        "top_k_density": top_k_density,
        "n_anomalies": float(n_anomalies),
        "n_normal": float(n_normal),
        "dataset_size": float(n),
        "num_features": float(num_features),
    }


def label_problems_ad(meta: dict,
                       thr_low_precision=0.50,
                       thr_low_recall=0.50,
                       thr_low_auc=0.70,
                       thr_low_pr_auc=0.30,
                       thr_cont_mismatch=0.05):
    return {
        "high_false_alarm_rate": int(meta["precision_at_k"] < thr_low_precision),
        "missed_anomalies": int(meta["recall_at_k"] < thr_low_recall),
        "poor_separation": int(meta["auc_roc"] < thr_low_auc),
        "low_pr_auc": int(meta["auc_pr"] < thr_low_pr_auc),
        "contamination_mismatch": int(meta["contamination_mismatch_abs"] > thr_cont_mismatch),
    }


PROBLEM_INFO_AD = {
    "high_false_alarm_rate": {
        "description": "Низкая precision — много ложных срабатываний, операторы тонут в шуме.",
        "recommendation": "Поднять порог детекции, добавить пост-фильтрацию на основе бизнес-правил, ансамблирование детекторов.",
    },
    "missed_anomalies": {
        "description": "Низкий recall — пропускаются реальные аномалии (опасно для фрода/безопасности).",
        "recommendation": "Понизить порог, добавить признаки контекста, использовать supervised-подход на исторически размеченных аномалиях.",
    },
    "poor_separation": {
        "description": "AUC-ROC ниже 0.7 — детектор плохо разделяет нормальное и аномальное поведение.",
        "recommendation": "Сменить модель (Isolation Forest → автоэнкодер / LOF / OneClassSVM), улучшить feature engineering, нормализация.",
    },
    "low_pr_auc": {
        "description": "Низкий AUC-PR — особенно критично при сильном дисбалансе (мало аномалий).",
        "recommendation": "Использовать metric learning, контрастивное обучение, балансировку через SMOTE/undersampling, threshold-tuning.",
    },
    "contamination_mismatch": {
        "description": "Оценка contamination сильно отличается от реальной доли аномалий.",
        "recommendation": "Откалибровать contamination на валидационной выборке, использовать holdout с известной долей аномалий, calibrated probabilities.",
    },
}
