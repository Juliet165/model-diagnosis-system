"""
Pipeline для регрессии.

Поддерживаемые проблемы (5 меток):
  1. overfitting              — большой gap между train_R2 и test_R2
  2. underfitting             — низкий train_R2
  3. poor_fit                 — test_R2 ниже порога (модель плохо предсказывает)
  4. high_relative_error      — MAPE выше порога
  5. high_residual_variance   — std остатков сильно больше чем std целевой
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                              r2_score, median_absolute_error, max_error)


META_FEATURES_REG = [
    "mae", "rmse", "mape", "median_ae", "max_error_val",
    "r2", "train_r2", "test_r2", "train_test_gap",
    "mean_y", "std_y", "target_range",
    "mae_to_std_ratio", "rmse_to_std_ratio",
    "residual_std", "residual_mean",
    "relative_residual_std",
    "dataset_size", "num_features",
]

LABEL_COLS_REG = [
    "overfitting", "underfitting", "poor_fit",
    "high_relative_error", "high_residual_variance",
]


def _safe_mape(y_true, y_pred):
    """MAPE с защитой от нулевых значений."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    eps = 1e-9
    denom = np.where(np.abs(y_true) < eps, eps, np.abs(y_true))
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def compute_metrics_reg(y_train, y_train_pred, y_test, y_test_pred,
                         dataset_size=None, num_features=None):
    """Считает все мета-признаки регрессии."""
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)
    mae = mean_absolute_error(y_test, y_test_pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, y_test_pred)))
    mape = _safe_mape(y_test, y_test_pred)
    median_ae = median_absolute_error(y_test, y_test_pred)
    try:
        me = float(max_error(y_test, y_test_pred))
    except Exception:
        me = float(np.max(np.abs(np.asarray(y_test) - np.asarray(y_test_pred))))

    mean_y = float(np.mean(y_test))
    std_y = float(np.std(y_test))
    target_range = float(np.max(y_test) - np.min(y_test))

    residuals = np.asarray(y_test) - np.asarray(y_test_pred)
    residual_std = float(np.std(residuals))
    residual_mean = float(np.mean(residuals))
    relative_residual_std = residual_std / std_y if std_y > 0 else 0.0

    return {
        "mae": float(mae),
        "rmse": rmse,
        "mape": mape,
        "median_ae": float(median_ae),
        "max_error_val": me,
        "r2": float(test_r2),
        "train_r2": float(train_r2),
        "test_r2": float(test_r2),
        "train_test_gap": float(train_r2 - test_r2),
        "mean_y": mean_y,
        "std_y": std_y,
        "target_range": target_range,
        "mae_to_std_ratio": float(mae / std_y) if std_y > 0 else 0.0,
        "rmse_to_std_ratio": rmse / std_y if std_y > 0 else 0.0,
        "residual_std": residual_std,
        "residual_mean": residual_mean,
        "relative_residual_std": float(relative_residual_std),
        "dataset_size": float(dataset_size or len(y_train) + len(y_test)),
        "num_features": float(num_features or 0),
    }


def label_problems_reg(meta: dict,
                        thr_overfit_gap=0.15,
                        thr_underfit_train=0.40,
                        thr_poor_fit_test=0.50,
                        thr_high_mape=0.30,
                        thr_high_residual=0.85):
    """5 бинарных меток для регрессии."""
    overfit = int(meta["train_test_gap"] > thr_overfit_gap)
    underfit = int(meta["train_r2"] < thr_underfit_train)
    poor_fit = int(meta["test_r2"] < thr_poor_fit_test)
    high_mape = int(meta["mape"] > thr_high_mape)
    high_var = int(meta["relative_residual_std"] > thr_high_residual)
    return {
        "overfitting": overfit,
        "underfitting": underfit,
        "poor_fit": poor_fit,
        "high_relative_error": high_mape,
        "high_residual_variance": high_var,
    }


PROBLEM_INFO_REG = {
    "overfitting": {
        "description": "Train R² значительно выше Test R² — модель запомнила обучающую выборку.",
        "recommendation": "Регуляризация (L1/L2 / уменьшение глубины), увеличение данных, кросс-валидация.",
    },
    "underfitting": {
        "description": "Низкий R² на обучающей выборке — модель слишком проста для данной задачи.",
        "recommendation": "Увеличьте сложность модели, добавьте нелинейные/полиномиальные признаки, ослабьте регуляризацию.",
    },
    "poor_fit": {
        "description": "Test R² ниже порога — модель слабо объясняет дисперсию целевой переменной.",
        "recommendation": "Проверьте качество признаков, попробуйте более мощную модель (Gradient Boosting), обработайте выбросы.",
    },
    "high_relative_error": {
        "description": "Высокая MAPE — относительная ошибка предсказаний слишком велика для практического применения.",
        "recommendation": "Логарифмирование таргета (если положительный), отдельная обработка малых значений, robust-метрики.",
    },
    "high_residual_variance": {
        "description": "Стандартное отклонение остатков сопоставимо со стандартным отклонением целевой переменной — модель почти не уменьшает неопределённость.",
        "recommendation": "Анализ остатков, проверка на гетероскедастичность, добавление новых признаков, feature engineering.",
    },
}
