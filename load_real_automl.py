"""
Loader для реальных метрик с AutoML-платформы.

Формат входного CSV (long format):
    launch_id, name, metric_stage, score

На выходе wide-формат с одной строкой на launch_id и колонками:
    accuracy, precision, recall, f1_score, train_score, test_score,
    train_test_gap, ... (имена совпадают с META_FEATURES для разных типов задач)

Затем определяется тип задачи и применяется multi-expert разметка.
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import sys
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.multitask.multi_expert_labelers import (
    get_experts, aggregate_experts, EXPERT_FACTORIES,
)


# ── Маппинг сырых названий метрик на наши имена ─────────────────────────────
# Reflection: для каждой стадии (train/test/valid) у нас будет колонка
# {our_name}_{stage}. Финальная мета-фича агрегируется ниже.
NAME_MAP = {
    # Бинарная
    "accuracy_score": "accuracy",
    "accuracy": "accuracy",
    "roc_auc_score": "roc_auc",
    "f1_score": "f1_score",
    "fbeta_score (beta: 1.0)": "f1_score",
    "precision_score": "precision",
    "precision_score (zero_division: 0)": "precision",
    "recall_score": "recall",
    "precision_recall_auc_score": "pr_auc",
    # Мультикласс
    "f1_score (average: macro)": "macro_f1",
    "macro_f1": "macro_f1",
    "f1_score (average: micro)": "micro_f1",
    "micro_f1": "micro_f1",
    "f1_score (average: weighted)": "weighted_f1",
    "weighted_f1": "weighted_f1",
    "precision_score (average: macro)": "macro_precision",
    "precision_score (average: macro, zero_division: 0)": "macro_precision",
    "macro_precision": "macro_precision",
    "recall_score (average: macro)": "macro_recall",
    "macro_recall": "macro_recall",
    "precision_score (average: micro)": "micro_precision",
    "precision_score (average: micro, zero_division: 0)": "micro_precision",
    "micro_precision": "micro_precision",
    "recall_score (average: micro)": "micro_recall",
    "micro_recall": "micro_recall",
    "precision_score (average: weighted)": "weighted_precision",
    "precision_score (average: weighted, zero_division: 0)": "weighted_precision",
    "weighted_precision": "weighted_precision",
    "weighted_recall": "weighted_recall",
    # Multilabel
    "hamming_loss": "hamming_loss",
    # Regression
    "mean_absolute_error": "mae",
    "mean_squared_error": "mse",
    "mean_absolute_percentage_error": "mape",
    "root_mean_squared_error": "rmse",
    "r2_score": "r2",
    # Time series
    "wsmape_median": "wsmape_median",
    "wsmape_std": "wsmape_std",
    "wsmape_w_mean": "wsmape_w_mean",
    # Служебные
    "n_rows": "n_rows",
    "n_features": "num_features",
    "class_ratio": "class_ratio",
    "overfitting_score": "platform_overfitting_score",
    "baseline_score": "baseline_score",
    "final_score": "final_score",
    "metric_score": "metric_score",
}


# ─────────────────────────────────────────────────────────────────────────
def classify_task(metric_set: set) -> str:
    """Определяет тип задачи по набору метрик launch."""
    has = lambda m: m in metric_set
    has_any = lambda *ms: any(m in metric_set for m in ms)
    has_prefix = lambda p: any(m.startswith(p) for m in metric_set)

    if has_any("mean_absolute_error", "r2_score", "root_mean_squared_error",
                "mean_squared_error", "mean_absolute_percentage_error"):
        return "regression"
    if has("hamming_loss") or has_prefix("f_beta_multilabel_"):
        return "multilabel"
    if has_any("wsmape_median", "wsmape_std", "wsmape_w_mean"):
        return "timeseries"
    if has_any("uplift_at_k", "uplift_auc_score", "qini_auc_score"):
        return "uplift"
    if has_any("macro_f1", "micro_f1", "weighted_f1") or any(
        ("average: macro" in m or "average: micro" in m or "average: weighted" in m)
        for m in metric_set
    ):
        return "multiclass"
    if has_any("roc_auc_score", "accuracy_score", "f1_score",
                "precision_recall_auc_score", "fbeta_score (beta: 1.0)"):
        return "binary"
    return "unknown"


def pivot_launch(group: pd.DataFrame) -> dict:
    """Преобразует long-формат для одного launch_id → плоский dict.

    Для каждой метрики `name` со стадией `stage` создаёт ключ
    `{our_name}_{stage}`. Затем добавляются производные мета-признаки.
    """
    out = {}
    for _, row in group.iterrows():
        name = row["name"]
        stage = row["metric_stage"]
        score = row["score"]
        if name not in NAME_MAP:
            continue
        canonical = NAME_MAP[name]
        # одна метрика может прийти несколько раз (с разными зап. форматами)
        # — берём максимальное по абсолютному значению (обычно одинаково)
        key = f"{canonical}_{stage}"
        if key in out:
            if pd.isna(out[key]) or (not pd.isna(score) and score > out[key]):
                out[key] = score
        else:
            out[key] = score
    return out


def derive_meta_features(row: dict, task_type: str) -> dict:
    """Строит финальные мета-признаки в формате нашей системы."""
    m = dict(row)  # копия

    def get(k, default=np.nan):
        v = m.get(k, default)
        return default if (v is None or (isinstance(v, float) and np.isnan(v))) else v

    # ── Главные test-метрики (наш формат: одно значение, не train/test/valid) ──
    if task_type == "binary":
        m["accuracy"] = get("accuracy_test", get("accuracy_valid", get("accuracy_train", np.nan)))
        m["precision"] = get("precision_test", get("precision_valid", get("precision_train", np.nan)))
        m["recall"] = get("recall_test", get("recall_valid", get("recall_train", np.nan)))
        m["f1_score"] = get("f1_score_test", get("f1_score_valid", get("f1_score_train", np.nan)))
        m["roc_auc"] = get("roc_auc_test", get("roc_auc_valid", get("roc_auc_train", np.nan)))

        m["train_score"] = get("accuracy_train", m.get("f1_score_train", np.nan))
        m["test_score"] = get("accuracy_test", get("accuracy_valid", m["train_score"]))
        if not np.isnan(m["train_score"]) and not np.isnan(m["test_score"]):
            m["train_test_gap"] = m["train_score"] - m["test_score"]
        else:
            m["train_test_gap"] = np.nan

        m["dataset_size"] = get("n_rows_train", get("n_rows_test", np.nan))
        m["num_features"] = get("num_features_train", get("num_features_test", np.nan))
        # imbalance_ratio: используем class_ratio если есть
        m["imbalance_ratio"] = get("class_ratio_train", 0.5)

        # производные
        prec = m["precision"] if not np.isnan(m.get("precision", np.nan)) else np.nan
        rec = m["recall"] if not np.isnan(m.get("recall", np.nan)) else np.nan
        if not np.isnan(prec) and not np.isnan(rec):
            m["precision_recall_gap"] = abs(prec - rec)
        if not np.isnan(m.get("f1_score", np.nan)):
            m["f1_vs_baseline"] = m["f1_score"] / 0.3
        if not np.isnan(m.get("accuracy", np.nan)):
            m["accuracy_vs_baseline"] = m["accuracy"] / 0.5

    elif task_type == "multiclass":
        m["accuracy"] = get("accuracy_test", get("accuracy_valid", np.nan))
        m["macro_f1"] = get("macro_f1_test", get("macro_f1_valid", np.nan))
        m["micro_f1"] = get("micro_f1_test", get("micro_f1_valid", np.nan))
        m["weighted_f1"] = get("weighted_f1_test", get("weighted_f1_valid", np.nan))
        m["macro_precision"] = get("macro_precision_test", get("macro_precision_valid", np.nan))
        m["macro_recall"] = get("macro_recall_test", get("macro_recall_valid", np.nan))
        m["balanced_accuracy"] = m.get("macro_recall", np.nan)

        m["train_score"] = get("accuracy_train", get("macro_f1_train", np.nan))
        m["test_score"] = get("accuracy_test", get("macro_f1_test", m["train_score"]))
        if not np.isnan(m["train_score"]) and not np.isnan(m["test_score"]):
            m["train_test_gap"] = m["train_score"] - m["test_score"]

        # Per-class метрик из CSV нет — оставляем NaN, мета-модель их обработает
        m["dataset_size"] = get("n_rows_train", get("n_rows_test", np.nan))
        m["num_features"] = get("num_features_train", get("num_features_test", np.nan))
        m["imbalance_ratio"] = get("class_ratio_train", 0.5)

    elif task_type == "regression":
        m["r2"] = get("r2_test", get("r2_valid", np.nan))
        m["mae"] = get("mae_test", get("mae_valid", np.nan))
        m["mape"] = get("mape_test", get("mape_valid", np.nan))
        m["rmse"] = get("rmse_test", get("rmse_valid", np.nan))
        m["mse"] = get("mse_test", get("mse_valid", np.nan))

        m["train_r2"] = get("r2_train", np.nan)
        m["train_score"] = m["train_r2"]
        m["test_score"] = m["r2"]
        if not np.isnan(m["train_score"]) and not np.isnan(m["test_score"]):
            m["train_test_gap"] = m["train_score"] - m["test_score"]

        # mae_norm — относительный mae (грубая оценка масштаба)
        # для нормализации используем 1.0 как условный масштаб
        m["mae_norm"] = m.get("mae", np.nan)
        m["residual_std_norm"] = np.nan  # нет в CSV
        m["residual_skew"] = np.nan
        if not np.isnan(m.get("r2", np.nan)):
            m["r2_vs_baseline"] = max(m["r2"], 0) / 0.3

        m["dataset_size"] = get("n_rows_train", get("n_rows_test", np.nan))
        m["num_features"] = get("num_features_train", get("num_features_test", np.nan))

    return m


# ─────────────────────────────────────────────────────────────────────────
def load_and_label(csv_path: Path, max_per_type: int = None,
                    save_dir: Path = None, verbose: bool = True):
    """Главная функция: читает CSV, пивотит, размечает.

    Returns: dict {task_type: pd.DataFrame с мета-признаками + soft + hard метками}
    """
    if verbose:
        print(f"Loading {csv_path}…")
    df = pd.read_csv(csv_path)
    if verbose:
        print(f"  {len(df):,} rows, {df.launch_id.nunique():,} unique launches")

    # Группировка по launch_id и pivot
    if verbose:
        print("Grouping & pivoting…")
    grouped = df.groupby("launch_id")
    rows = []
    types = []
    for launch_id, group in grouped:
        metric_set = set(group["name"].unique())
        ttype = classify_task(metric_set)
        if ttype in {"unknown", "uplift"}:
            continue  # uplift у нас не поддерживается
        if ttype not in EXPERT_FACTORIES:
            continue  # размечать умеем только binary/multiclass/regression пока
        flat = pivot_launch(group)
        flat["__launch_id"] = launch_id
        flat["__task_type"] = ttype
        rows.append(flat)
        types.append(ttype)

    raw_df = pd.DataFrame(rows)
    if verbose:
        print(f"  Pivoted: {len(raw_df)} launches with supported task types")
        print(raw_df["__task_type"].value_counts().to_string())

    # Разметка по типу задачи
    out_per_type = {}
    for ttype in raw_df["__task_type"].unique():
        sub = raw_df[raw_df["__task_type"] == ttype].copy()

        # Сначала строим мета-признаки
        meta_rows = sub.apply(
            lambda row: derive_meta_features(row.to_dict(), ttype), axis=1
        )
        meta_df = pd.DataFrame(meta_rows.tolist(), index=sub.index)

        # Limit
        if max_per_type is not None and len(meta_df) > max_per_type:
            meta_df = meta_df.sample(n=max_per_type, random_state=42).reset_index(drop=True)

        # Multi-expert разметка
        experts = get_experts(ttype, reference_df=meta_df)
        soft_labels = []
        hard_labels = []
        for _, row in meta_df.iterrows():
            agg = aggregate_experts(row.to_dict(), experts, mode="all")
            soft_labels.append({k: v["soft"] for k, v in agg.items()})
            hard_labels.append({k: v["hard"] for k, v in agg.items()})

        soft_df = pd.DataFrame(soft_labels).add_prefix("soft__")
        hard_df = pd.DataFrame(hard_labels)

        out = pd.concat([
            meta_df.reset_index(drop=True),
            soft_df.reset_index(drop=True),
            hard_df.reset_index(drop=True),
        ], axis=1)
        out["__task_type"] = ttype
        out["__source"] = "real_automl"
        out_per_type[ttype] = out

        if verbose:
            print(f"  → {ttype}: {len(out)} examples, {soft_df.shape[1]} soft labels")

    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        for ttype, df_out in out_per_type.items():
            p = save_dir / f"real_labeled_{ttype}.csv"
            df_out.to_csv(p, index=False)
            if verbose:
                print(f"  saved → {p}")

    return out_per_type


if __name__ == "__main__":
    csv_path = ROOT / "data" / "raw" / "metrics_automl.csv"
    save_dir = ROOT / "results"
    out = load_and_label(csv_path, save_dir=save_dir, verbose=True)
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for ttype, df_out in out.items():
        soft_cols = [c for c in df_out.columns if c.startswith("soft__")]
        n_have_data = df_out[soft_cols].notna().any(axis=1).sum()
        print(f"  {ttype}: {len(df_out)} launches")
        for c in soft_cols:
            label = c.replace("soft__", "")
            mean = df_out[c].mean()
            std = df_out[c].std()
            print(f"     {label:30s}  μ={mean:.3f}  σ={std:.3f}")
