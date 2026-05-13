"""
Обучение META-ML модели для multiclass классификации.
Источники:
  - sklearn.datasets: iris, wine, digits
  - sklearn make_classification (n_classes=3..6, разная сложность)
  - реальные multiclass из data/raw: WineQT, fetal_health
Производит ~250+ моделей (5+ датасетов × ~50 вариаций).
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import os
import matplotlib
matplotlib.use("Agg")
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.datasets import (load_iris, load_wine, load_digits,
                                make_classification)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, accuracy_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))
from src.multitask.multiclass_pipeline import (
    META_FEATURES_MC, LABEL_COLS_MC,
    compute_metrics_mc, label_problems_mc,
)


# ── Список конфигураций моделей ──────────────────────────────────────────────
def model_configs():
    return [
        ("LR_very_weak",  LogisticRegression(C=0.001, max_iter=20)),
        ("LR_weak",       LogisticRegression(C=0.01, max_iter=50)),
        ("LR_normal",     LogisticRegression(C=1.0, max_iter=1000)),
        ("LR_normal_v2",  LogisticRegression(C=10.0, max_iter=1000)),
        ("RF_very_weak",  RandomForestClassifier(n_estimators=5, max_depth=1, random_state=42)),
        ("RF_weak",       RandomForestClassifier(n_estimators=10, max_depth=2, random_state=42)),
        ("RF_normal",     RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)),
        ("RF_normal_v2",  RandomForestClassifier(n_estimators=150, max_depth=10, random_state=123)),
        ("RF_overfit",    RandomForestClassifier(n_estimators=300, max_depth=None,
                                                  min_samples_leaf=1, random_state=42)),
        ("GB_weak",       GradientBoostingClassifier(n_estimators=10, max_depth=1, random_state=42)),
        ("GB_normal",     GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)),
        ("GB_overfit",    GradientBoostingClassifier(n_estimators=500, max_depth=10, random_state=42)),
    ]


def real_datasets():
    """Загружаем реальные multiclass датасеты из data/raw/."""
    out = []
    raw = ROOT / "data" / "raw"

    # WineQT.csv
    p = raw / "WineQT.csv"
    if p.exists():
        df = pd.read_csv(p).drop(columns=["Id"], errors="ignore")
        y = df["quality"].values
        X = df.drop(columns=["quality"]).values
        if len(np.unique(y)) >= 3:
            out.append(("wine_quality_mc", X, y))

    # fetal_health.csv (3 класса)
    p = raw / "fetal_health.csv"
    if p.exists():
        df = pd.read_csv(p)
        y = df["fetal_health"].astype(int).values
        X = df.drop(columns=["fetal_health"]).values
        out.append(("fetal_health_mc", X, y))

    return out


def synthetic_datasets():
    """Генерируем синтетические multiclass."""
    sets = []
    rng = 0
    for n_classes in [3, 4, 5, 6]:
        for n_samples, n_inf, weights in [
            (1000, 8, None),
            (1500, 10, None),
            (2000, 12, [0.5, 0.2, 0.15] + [0.15 / max(1, n_classes-3)] * (n_classes-3))
            if n_classes >= 3 else (None, None, None),
        ]:
            if n_samples is None:
                continue
            try:
                w = weights if weights is not None else None
                if w is not None:
                    w = w[:n_classes]
                    s = sum(w)
                    w = [x/s for x in w]
                X, y = make_classification(
                    n_samples=n_samples, n_features=15, n_informative=n_inf,
                    n_redundant=2, n_classes=n_classes, n_clusters_per_class=1,
                    weights=w, random_state=rng,
                )
                sets.append((f"synth_{n_classes}c_{n_samples}", X, y))
                rng += 1
            except Exception:
                pass
    return sets


def sklearn_datasets():
    sets = []
    iris = load_iris()
    sets.append(("iris", iris.data, iris.target))
    wine = load_wine()
    sets.append(("wine_sklearn", wine.data, wine.target))
    digits = load_digits()
    sets.append(("digits", digits.data, digits.target))
    return sets


def main():
    print("=" * 70)
    print("MULTICLASS META-ML TRAINING")
    print("=" * 70)

    datasets = sklearn_datasets() + real_datasets() + synthetic_datasets()
    print(f"Datasets: {len(datasets)}")
    for name, X, y in datasets:
        print(f"  {name}: shape={X.shape}, classes={len(np.unique(y))}")

    rows = []
    for ds_name, X, y in datasets:
        if hasattr(y, "dtype") and y.dtype == object:
            y = LabelEncoder().fit_transform(y)
        try:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3,
                                                    stratify=y, random_state=42)
        except ValueError:
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)

        for model_name, model in model_configs():
            try:
                Xtr_arr = np.asarray(Xtr, dtype=float)
                Xte_arr = np.asarray(Xte, dtype=float)
                model.fit(Xtr_arr, ytr)
                ypred_train = model.predict(Xtr_arr)
                ypred_test = model.predict(Xte_arr)
                ypred_proba = None
                try:
                    ypred_proba = model.predict_proba(Xte_arr)
                except Exception:
                    pass

                meta = compute_metrics_mc(
                    ytr, ypred_train, yte, ypred_test,
                    y_test_proba=ypred_proba,
                    dataset_size=len(X), num_features=X.shape[1],
                )
                labels = label_problems_mc(meta)
                row = {"dataset_name": ds_name, "model_name": model_name,
                        **meta, **labels}
                rows.append(row)
            except Exception as e:
                pass

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "labeled_data_multiclass.csv", index=False)
    print(f"\n✓ Total examples: {len(df)}")
    print(df["dataset_name"].value_counts().to_string())
    print("\nLabel distribution:")
    for lbl in LABEL_COLS_MC:
        print(f"  {lbl:25s}: {df[lbl].sum():3d} / {len(df)}  ({df[lbl].mean()*100:5.1f}%)")

    # ── обучение мета-модели ─────────────────────────────────────────────────
    X_meta = df[META_FEATURES_MC].values
    y_meta = df[LABEL_COLS_MC].values
    X_train, X_test, y_train, y_test = train_test_split(
        X_meta, y_meta, test_size=0.2, random_state=42)

    base = lgb.LGBMClassifier(n_estimators=100, max_depth=5,
                                learning_rate=0.1, random_state=42, verbose=-1)
    meta_model = MultiOutputClassifier(base)
    meta_model.fit(X_train, y_train)

    y_pred = meta_model.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    overall_acc = accuracy_score(y_test, y_pred)
    print(f"\nMETA-MODEL EVALUATION (multiclass):")
    print(f"  Overall accuracy: {overall_acc:.3f}")
    print(f"  Macro F1:         {macro_f1:.3f}")

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({
        "model": meta_model,
        "feature_names": META_FEATURES_MC,
        "label_names": LABEL_COLS_MC,
        "task_type": "multiclass",
    }, models_dir / "meta_model_multiclass.pkl")
    print(f"\n✓ Saved → {models_dir / 'meta_model_multiclass.pkl'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
