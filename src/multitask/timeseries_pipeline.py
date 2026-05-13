"""
Pipeline для прогнозирования временных рядов.

5 проблем:
  1. high_relative_error      — высокая MAPE
  2. not_better_than_naive    — модель не лучше наивного прогноза (MAE/naive_MAE >= 1)
  3. autocorrelated_residuals — сильная автокорреляция остатков (lag 1)
  4. poor_fit                 — низкий R²
  5. high_residual_variance   — std остатков сопоставим со std целевой
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


META_FEATURES_TS = [
    "mae", "rmse", "mape", "smape", "mase",
    "r2",
    "naive_mae", "mae_to_naive_ratio",
    "residual_acf_lag1", "residual_std",
    "relative_residual_std",
    "trend_correlation", "seasonality_strength",
    "mean_y", "std_y", "target_range",
    "horizon", "history_length", "num_features",
]

LABEL_COLS_TS = [
    "high_relative_error", "not_better_than_naive",
    "autocorrelated_residuals", "poor_fit",
    "high_residual_variance",
]


def _smape(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    denom = (np.abs(y_true) + np.abs(y_pred)) / 2 + 1e-9
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def _mape(y_true, y_pred):
    y_true = np.asarray(y_true, float); y_pred = np.asarray(y_pred, float)
    denom = np.where(np.abs(y_true) < 1e-9, 1e-9, np.abs(y_true))
    return float(np.mean(np.abs(y_true - y_pred) / denom))


def _acf_lag1(x):
    """Pearson autocorrelation at lag 1."""
    x = np.asarray(x, float)
    if len(x) < 3 or np.std(x) == 0:
        return 0.0
    return float(np.corrcoef(x[:-1], x[1:])[0, 1])


def compute_metrics_ts(y_train, y_test, y_pred,
                        history=None, num_features=1):
    """
    y_train: история (для наивного бейзлайна последнее значение / сезон).
    y_test:  фактические значения горизонта.
    y_pred:  прогноз модели.
    """
    y_train = np.asarray(y_train, float)
    y_test = np.asarray(y_test, float)
    y_pred = np.asarray(y_pred, float)

    mae = float(mean_absolute_error(y_test, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mape = _mape(y_test, y_pred)
    smape = _smape(y_test, y_pred)
    r2 = float(r2_score(y_test, y_pred)) if np.std(y_test) > 0 else 0.0

    # Naive forecast — повторение последнего значения истории
    naive_pred = np.full_like(y_test, fill_value=y_train[-1] if len(y_train) else 0.0)
    naive_mae = float(mean_absolute_error(y_test, naive_pred))
    mae_to_naive = mae / naive_mae if naive_mae > 0 else 1.0

    # MASE: MAE / (среднее абсолютной разности первого порядка обучающей серии)
    if len(y_train) > 1:
        mase_denom = float(np.mean(np.abs(np.diff(y_train))))
        mase = mae / mase_denom if mase_denom > 0 else mae
    else:
        mase = mae

    residuals = y_test - y_pred
    residual_std = float(np.std(residuals))
    residual_acf = _acf_lag1(residuals)

    std_y = float(np.std(y_test))
    mean_y = float(np.mean(y_test))
    target_range = float(np.max(y_test) - np.min(y_test))
    relative_resid = residual_std / std_y if std_y > 0 else 0.0

    # trend correlation: насколько y_test коррелирует с временем
    t = np.arange(len(y_test))
    trend_corr = float(np.corrcoef(t, y_test)[0, 1]) if len(y_test) > 2 and np.std(y_test) > 0 else 0.0

    # seasonality strength: std скользящего среднего vs std исходного ряда
    if len(y_train) >= 14:
        roll = np.convolve(y_train, np.ones(7) / 7, mode="valid")
        seasonality = 1.0 - np.var(y_train[6:6 + len(roll)] - roll) / (np.var(y_train) + 1e-9)
        seasonality = float(max(0.0, min(1.0, seasonality)))
    else:
        seasonality = 0.0

    return {
        "mae": mae, "rmse": rmse, "mape": mape, "smape": smape, "mase": float(mase),
        "r2": r2,
        "naive_mae": naive_mae, "mae_to_naive_ratio": float(mae_to_naive),
        "residual_acf_lag1": float(residual_acf),
        "residual_std": residual_std,
        "relative_residual_std": float(relative_resid),
        "trend_correlation": trend_corr,
        "seasonality_strength": seasonality,
        "mean_y": mean_y, "std_y": std_y, "target_range": target_range,
        "horizon": float(len(y_test)),
        "history_length": float(len(y_train)),
        "num_features": float(num_features),
    }


def label_problems_ts(meta: dict,
                       thr_high_mape=0.20,
                       thr_naive_ratio=1.0,
                       thr_acf=0.30,
                       thr_poor_r2=0.40,
                       thr_high_resid=0.85):
    return {
        "high_relative_error": int(meta["mape"] > thr_high_mape),
        "not_better_than_naive": int(meta["mae_to_naive_ratio"] >= thr_naive_ratio),
        "autocorrelated_residuals": int(abs(meta["residual_acf_lag1"]) > thr_acf),
        "poor_fit": int(meta["r2"] < thr_poor_r2),
        "high_residual_variance": int(meta["relative_residual_std"] > thr_high_resid),
    }


PROBLEM_INFO_TS = {
    "high_relative_error": {
        "description": "MAPE превышает порог — относительная ошибка прогноза слишком велика.",
        "recommendation": "Логарифмирование таргета, обработка выбросов, добавление сезонных и календарных признаков.",
    },
    "not_better_than_naive": {
        "description": "Модель не превосходит наивный прогноз (повторение последнего значения).",
        "recommendation": "Проверить наличие сигнала в данных, добавить лаги/сезонные компоненты, попробовать ARIMA/Prophet/градиентный бустинг с лаговыми признаками.",
    },
    "autocorrelated_residuals": {
        "description": "Остатки модели сильно автокоррелированы — есть неучтённая структура (тренд или сезонность).",
        "recommendation": "Добавить лаговые признаки, сезонную декомпозицию (STL), дифференцирование ряда, использовать SARIMA.",
    },
    "poor_fit": {
        "description": "Низкий R² — модель плохо объясняет дисперсию ряда.",
        "recommendation": "Усложнить модель, добавить экзогенные признаки, попробовать ансамбль или нейросетевой подход (LSTM/Temporal Fusion).",
    },
    "high_residual_variance": {
        "description": "Стандартное отклонение остатков сопоставимо со std целевой переменной — модель почти не уменьшает неопределённость.",
        "recommendation": "Исследовать гетероскедастичность, разбить ряд на режимы, использовать модели с переменной волатильностью (GARCH).",
    },
}
