"""
Multi-expert разметчики проблем ML-моделей.

Идея: вместо ОДНОГО rule-based размечать каждую проблему мнениями
N независимых «экспертов» с разной логикой. Финальная метка =
soft-consensus (среднее) или majority vote.

Эксперты:
  E1 — Строгий: низкие пороги, склонен находить проблему
  E2 — Расслабленный: высокие пороги, консервативный
  E3 — Композитный: требует комбинации сигналов
  E4 — Статистический: пороги адаптивные (перцентили)
  E5 — Шумный: строгие правила + случайный flip 3–5%

Это не даёт мета-модели «выучить наизусть» один rule-based —
она вынуждена усреднять разные взгляды и в зоне расхождения
естественно даёт промежуточные probabilities.
"""
from __future__ import annotations
import numpy as np
from typing import Callable


# ─────────────────────────────────────────────────────────────────────────
# БИНАРНАЯ КЛАССИФИКАЦИЯ
# ─────────────────────────────────────────────────────────────────────────
def _bin_e1_strict(meta):
    """Строгий: чувствительно ловит проблемы (низкие пороги)."""
    return {
        "overfitting": int(meta.get("train_test_gap", 0) > 0.06),
        "underfitting": int(meta.get("train_score", 1.0) < 0.65),
        "class_imbalance_issue": int(
            (meta.get("recall", 1.0) < 0.6)
            and (meta.get("imbalance_ratio", 1.0) < 0.4)
        ),
        "low_precision": int(meta.get("precision", 1.0) < 0.7),
        "low_recall": int(meta.get("recall", 1.0) < 0.7),
    }


def _bin_e2_relaxed(meta):
    """Расслабленный: только когда проблема явная (высокие пороги)."""
    return {
        "overfitting": int(meta.get("train_test_gap", 0) > 0.15),
        "underfitting": int(meta.get("train_score", 1.0) < 0.45),
        "class_imbalance_issue": int(
            (meta.get("recall", 1.0) < 0.4)
            and (meta.get("imbalance_ratio", 1.0) < 0.2)
        ),
        "low_precision": int(meta.get("precision", 1.0) < 0.5),
        "low_recall": int(meta.get("recall", 1.0) < 0.5),
    }


def _bin_e3_composite(meta):
    """Композитный: требует комбинации сигналов одновременно."""
    gap = meta.get("train_test_gap", 0)
    train = meta.get("train_score", 1.0)
    test = meta.get("test_score", train)
    pr_gap = abs(meta.get("precision", 1.0) - meta.get("recall", 1.0))

    overfit = int(gap > 0.10 and train > 0.85 and test < train - 0.05)
    underfit = int(train < 0.55 and meta.get("f1_vs_baseline", 2.0) < 1.2)
    imb = int(
        meta.get("imbalance_ratio", 1.0) < 0.3
        and meta.get("recall", 1.0) < 0.6
        and meta.get("precision", 1.0) > meta.get("recall", 1.0) + 0.15
    )
    low_p = int(
        meta.get("precision", 1.0) < 0.6
        and pr_gap > 0.10
    )
    low_r = int(
        meta.get("recall", 1.0) < 0.6
        and pr_gap > 0.10
    )
    return {
        "overfitting": overfit,
        "underfitting": underfit,
        "class_imbalance_issue": imb,
        "low_precision": low_p,
        "low_recall": low_r,
    }


def _bin_e4_statistical_factory(reference_df=None):
    """Статистический эксперт — пороги по перцентилям относительно reference_df.
    Если reference_df=None, используются разумные дефолты.
    """
    # Дефолты, если статистика не предоставлена
    thr_gap = 0.085
    thr_train = 0.58
    thr_prec = 0.62
    thr_rec = 0.62
    thr_imb = 0.32

    if reference_df is not None and len(reference_df) > 0:
        if "train_test_gap" in reference_df.columns:
            v = reference_df["train_test_gap"].dropna()
            if len(v) > 10:
                thr_gap = float(np.percentile(v, 80))
        if "train_score" in reference_df.columns:
            v = reference_df["train_score"].dropna()
            if len(v) > 10:
                thr_train = float(np.percentile(v, 15))
        if "precision" in reference_df.columns:
            v = reference_df["precision"].dropna()
            if len(v) > 10:
                thr_prec = float(np.percentile(v, 20))
        if "recall" in reference_df.columns:
            v = reference_df["recall"].dropna()
            if len(v) > 10:
                thr_rec = float(np.percentile(v, 20))
        if "imbalance_ratio" in reference_df.columns:
            v = reference_df["imbalance_ratio"].dropna()
            if len(v) > 10:
                thr_imb = float(np.percentile(v, 25))

    def _label(meta):
        return {
            "overfitting": int(meta.get("train_test_gap", 0) > thr_gap),
            "underfitting": int(meta.get("train_score", 1.0) < thr_train),
            "class_imbalance_issue": int(
                meta.get("imbalance_ratio", 1.0) < thr_imb
                and meta.get("recall", 1.0) < thr_rec
            ),
            "low_precision": int(meta.get("precision", 1.0) < thr_prec),
            "low_recall": int(meta.get("recall", 1.0) < thr_rec),
        }
    return _label


def _bin_e5_noisy_factory(seed=42, flip_prob=0.04):
    """Шумный: композитные правила + случайные flip'ы (имитация ошибок аннотатора)."""
    rng = np.random.default_rng(seed)

    def _label(meta):
        base = _bin_e3_composite(meta)
        out = {}
        for k, v in base.items():
            if rng.random() < flip_prob:
                out[k] = 1 - v
            else:
                out[k] = v
        return out
    return _label


def make_binary_experts(reference_df=None, noise_seed=42):
    """Возвращает 5 экспертов для бинарной задачи."""
    return [
        ("strict", _bin_e1_strict),
        ("relaxed", _bin_e2_relaxed),
        ("composite", _bin_e3_composite),
        ("statistical", _bin_e4_statistical_factory(reference_df)),
        ("noisy", _bin_e5_noisy_factory(noise_seed)),
    ]


# ─────────────────────────────────────────────────────────────────────────
# MULTICLASS
# ─────────────────────────────────────────────────────────────────────────
def _mc_e1_strict(meta):
    return {
        "overfitting": int(meta.get("train_test_gap", 0) > 0.06),
        "underfitting": int(meta.get("train_score", 1.0) < 0.65),
        "severe_class_imbalance": int(meta.get("min_class_recall", 1.0) < 0.55),
        "low_macro_f1": int(meta.get("macro_f1", 1.0) < 0.70),
        "poor_minority_class": int(
            meta.get("max_class_f1", 1.0) - meta.get("min_class_f1", 1.0) > 0.12
        ),
    }


def _mc_e2_relaxed(meta):
    return {
        "overfitting": int(meta.get("train_test_gap", 0) > 0.15),
        "underfitting": int(meta.get("train_score", 1.0) < 0.45),
        "severe_class_imbalance": int(meta.get("min_class_recall", 1.0) < 0.25),
        "low_macro_f1": int(meta.get("macro_f1", 1.0) < 0.50),
        "poor_minority_class": int(
            meta.get("max_class_f1", 1.0) - meta.get("min_class_f1", 1.0) > 0.30
        ),
    }


def _mc_e3_composite(meta):
    gap = meta.get("train_test_gap", 0)
    train = meta.get("train_score", 1.0)
    return {
        "overfitting": int(gap > 0.10 and train > 0.80),
        "underfitting": int(
            train < 0.55 and meta.get("macro_f1", 1.0) < 0.55
        ),
        "severe_class_imbalance": int(
            meta.get("min_class_recall", 1.0) < 0.40
            and meta.get("class_recall_std", 0) > 0.12
        ),
        "low_macro_f1": int(
            meta.get("macro_f1", 1.0) < 0.60
            and meta.get("accuracy", 1.0) < 0.75
        ),
        "poor_minority_class": int(
            meta.get("class_f1_std", 0) > 0.15
            and meta.get("max_class_f1", 1.0) - meta.get("min_class_f1", 1.0) > 0.20
        ),
    }


def _mc_e4_statistical_factory(reference_df=None):
    thr_gap = 0.10; thr_train = 0.55; thr_min_recall = 0.40
    thr_macro = 0.60; thr_class_gap = 0.20

    if reference_df is not None and len(reference_df) > 0:
        for col, attr, p in [
            ("train_test_gap", "thr_gap", 80),
            ("train_score", "thr_train", 15),
            ("min_class_recall", "thr_min_recall", 20),
            ("macro_f1", "thr_macro", 25),
        ]:
            if col in reference_df.columns:
                v = reference_df[col].dropna()
                if len(v) > 10:
                    locals()[attr] = float(np.percentile(v, p))

    def _label(meta):
        return {
            "overfitting": int(meta.get("train_test_gap", 0) > thr_gap),
            "underfitting": int(meta.get("train_score", 1.0) < thr_train),
            "severe_class_imbalance": int(
                meta.get("min_class_recall", 1.0) < thr_min_recall
            ),
            "low_macro_f1": int(meta.get("macro_f1", 1.0) < thr_macro),
            "poor_minority_class": int(
                meta.get("max_class_f1", 1.0) - meta.get("min_class_f1", 1.0) > thr_class_gap
            ),
        }
    return _label


def _mc_e5_noisy_factory(seed=43, flip_prob=0.04):
    rng = np.random.default_rng(seed)

    def _label(meta):
        base = _mc_e3_composite(meta)
        out = {}
        for k, v in base.items():
            if rng.random() < flip_prob:
                out[k] = 1 - v
            else:
                out[k] = v
        return out
    return _label


def make_multiclass_experts(reference_df=None, noise_seed=43):
    return [
        ("strict", _mc_e1_strict),
        ("relaxed", _mc_e2_relaxed),
        ("composite", _mc_e3_composite),
        ("statistical", _mc_e4_statistical_factory(reference_df)),
        ("noisy", _mc_e5_noisy_factory(noise_seed)),
    ]


# ─────────────────────────────────────────────────────────────────────────
# REGRESSION
# ─────────────────────────────────────────────────────────────────────────
def _reg_e1_strict(meta):
    r2 = meta.get("r2", meta.get("test_score", 0.5))
    train_r2 = meta.get("train_r2", meta.get("train_score", r2))
    return {
        "overfitting": int(train_r2 - r2 > 0.06),
        "underfitting": int(train_r2 < 0.45),
        "poor_fit": int(r2 < 0.50),
        "high_relative_error": int(meta.get("mape", 0) > 0.20),
        "high_residual_variance": int(meta.get("residual_std_norm", 0) > 0.12),
    }


def _reg_e2_relaxed(meta):
    r2 = meta.get("r2", meta.get("test_score", 0.5))
    train_r2 = meta.get("train_r2", meta.get("train_score", r2))
    return {
        "overfitting": int(train_r2 - r2 > 0.15),
        "underfitting": int(train_r2 < 0.25),
        "poor_fit": int(r2 < 0.30),
        "high_relative_error": int(meta.get("mape", 0) > 0.40),
        "high_residual_variance": int(meta.get("residual_std_norm", 0) > 0.25),
    }


def _reg_e3_composite(meta):
    r2 = meta.get("r2", meta.get("test_score", 0.5))
    train_r2 = meta.get("train_r2", meta.get("train_score", r2))
    return {
        "overfitting": int((train_r2 - r2 > 0.10) and (train_r2 > 0.7)),
        "underfitting": int(train_r2 < 0.40 and r2 < 0.40),
        "poor_fit": int(r2 < 0.45 and meta.get("r2_vs_baseline", 1.0) < 1.3),
        "high_relative_error": int(
            meta.get("mape", 0) > 0.25
            and meta.get("mae_norm", 0) > 0.10
        ),
        "high_residual_variance": int(
            meta.get("residual_std_norm", 0) > 0.18
            and abs(meta.get("residual_skew", 0)) > 0.5
        ),
    }


def _reg_e4_statistical_factory(reference_df=None):
    thr_gap = 0.08; thr_r2 = 0.40; thr_mape = 0.25; thr_resid = 0.18

    def _label(meta):
        r2 = meta.get("r2", meta.get("test_score", 0.5))
        train_r2 = meta.get("train_r2", meta.get("train_score", r2))
        return {
            "overfitting": int(train_r2 - r2 > thr_gap),
            "underfitting": int(train_r2 < 0.35),
            "poor_fit": int(r2 < thr_r2),
            "high_relative_error": int(meta.get("mape", 0) > thr_mape),
            "high_residual_variance": int(meta.get("residual_std_norm", 0) > thr_resid),
        }
    return _label


def _reg_e5_noisy_factory(seed=44, flip_prob=0.04):
    rng = np.random.default_rng(seed)

    def _label(meta):
        base = _reg_e3_composite(meta)
        out = {}
        for k, v in base.items():
            out[k] = 1 - v if rng.random() < flip_prob else v
        return out
    return _label


def make_regression_experts(reference_df=None, noise_seed=44):
    return [
        ("strict", _reg_e1_strict),
        ("relaxed", _reg_e2_relaxed),
        ("composite", _reg_e3_composite),
        ("statistical", _reg_e4_statistical_factory(reference_df)),
        ("noisy", _reg_e5_noisy_factory(noise_seed)),
    ]


# ─────────────────────────────────────────────────────────────────────────
# Универсальный агрегатор
# ─────────────────────────────────────────────────────────────────────────
def aggregate_experts(meta: dict, experts: list, mode: str = "soft"):
    """Применяет всех экспертов и возвращает консенсус.

    mode='soft' → среднее по экспертам ∈ [0, 1]
    mode='hard' → majority vote ∈ {0, 1}
    mode='all'  → dict с {label: (soft, hard, votes)}
    """
    all_labels = [fn(meta) for _, fn in experts]
    keys = all_labels[0].keys()
    n = len(experts)
    out = {}
    for k in keys:
        votes = [d[k] for d in all_labels]
        soft = float(np.mean(votes))
        hard = int(soft >= 0.5)
        if mode == "soft":
            out[k] = soft
        elif mode == "hard":
            out[k] = hard
        else:
            out[k] = {"soft": soft, "hard": hard, "votes": tuple(votes)}
    return out


# Реестр для всех типов задач
EXPERT_FACTORIES = {
    "binary": make_binary_experts,
    "multiclass": make_multiclass_experts,
    "regression": make_regression_experts,
}


def get_experts(task_type: str, reference_df=None):
    """Возвращает 5 экспертов для заданного типа задачи."""
    factory = EXPERT_FACTORIES.get(task_type)
    if factory is None:
        raise ValueError(f"No expert factory for task_type={task_type}")
    return factory(reference_df=reference_df)
