"""
Обучение META-ML модели для регрессии.
Источники:
  - sklearn.datasets: california_housing, diabetes (regression)
  - sklearn make_regression (различная сложность и шум)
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
from sklearn.datasets import fetch_california_housing, load_diabetes, make_regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, accuracy_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
import sys
sys.path.insert(0, str(ROOT))
from src.multitask.regression_pipeline import (
    META_FEATURES_REG, LABEL_COLS_REG,
    compute_metrics_reg, label_problems_reg,
)


def model_configs():
    return [
        ("LinReg",        LinearRegression()),
        ("Ridge_strong",  Ridge(alpha=100.0)),
        ("Ridge_weak",    Ridge(alpha=0.01)),
        ("Lasso_strong",  Lasso(alpha=10.0)),
        ("DT_very_weak",  DecisionTreeRegressor(max_depth=1, random_state=42)),
        ("DT_weak",       DecisionTreeRegressor(max_depth=3, random_state=42)),
        ("DT_overfit",    DecisionTreeRegressor(max_depth=None, random_state=42)),
        ("RF_weak",       RandomForestRegressor(n_estimators=10, max_depth=2, random_state=42)),
        ("RF_normal",     RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)),
        ("RF_overfit",    RandomForestRegressor(n_estimators=500, max_depth=None,
                                                  min_samples_leaf=1, random_state=42)),
        ("GB_normal",     GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)),
        ("GB_overfit",    GradientBoostingRegressor(n_estimators=500, max_depth=10, random_state=42)),
    ]


def datasets():
    sets = []
    # California housing
    try:
        ch = fetch_california_housing()
        sets.append(("california", ch.data, ch.target))
    except Exception:
        pass
    # Diabetes (regression)
    diab = load_diabetes()
    sets.append(("diabetes_reg", diab.data, diab.target))

    # Synthetic regression — разная сложность
    rng = 0
    for n_features, n_inf, noise, n_samples in [
        (10, 5,  10.0, 1500),
        (20, 10, 30.0, 2000),
        (15, 3,  5.0,  1000),
        (30, 15, 50.0, 2500),
        (10, 8,  100.0, 1500),  # сильный шум
        (5,  5,  0.5,  800),    # почти линейная
    ]:
        try:
            X, y = make_regression(n_samples=n_samples, n_features=n_features,
                                    n_informative=n_inf, noise=noise,
                                    random_state=rng)
            sets.append((f"synth_reg_{rng}", X, y))
            rng += 1
        except Exception:
            pass
    return sets


def main():
    print("=" * 70)
    print("REGRESSION META-ML TRAINING")
    print("=" * 70)

    sets = datasets()
    print(f"Datasets: {len(sets)}")
    for n, X, y in sets:
        print(f"  {n}: shape={X.shape}, y_range=({y.min():.2f}, {y.max():.2f})")

    rows = []
    for ds_name, X, y in sets:
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=42)
        for mn, model in model_configs():
            try:
                Xtr_arr = np.asarray(Xtr, dtype=float)
                Xte_arr = np.asarray(Xte, dtype=float)
                ytr_arr = np.asarray(ytr, dtype=float)
                yte_arr = np.asarray(yte, dtype=float)
                model.fit(Xtr_arr, ytr_arr)
                ypred_tr = model.predict(Xtr_arr)
                ypred_te = model.predict(Xte_arr)
                meta = compute_metrics_reg(ytr_arr, ypred_tr, yte_arr, ypred_te,
                                            dataset_size=len(X),
                                            num_features=X.shape[1])
                labels = label_problems_reg(meta)
                row = {"dataset_name": ds_name, "model_name": mn,
                        **meta, **labels}
                rows.append(row)
            except Exception:
                pass

    df = pd.DataFrame(rows)
    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    df.to_csv(out_dir / "labeled_data_regression.csv", index=False)
    print(f"\n✓ Total examples: {len(df)}")
    print(df["dataset_name"].value_counts().to_string())
    print("\nLabel distribution:")
    for lbl in LABEL_COLS_REG:
        print(f"  {lbl:25s}: {df[lbl].sum():3d} / {len(df)}  ({df[lbl].mean()*100:5.1f}%)")

    # ── мета-модель ──────────────────────────────────────────────────────────
    X_meta = df[META_FEATURES_REG].values
    y_meta = df[LABEL_COLS_REG].values

    # Если в каком-то столбце все 0 или все 1 — добавляем 1 искусственный пример
    # чтобы train_test_split + sklearn не падали
    for j, lbl in enumerate(LABEL_COLS_REG):
        if y_meta[:, j].sum() == 0:
            print(f"  ⚠ Метка {lbl} ни разу не встретилась — пропустим обучение для неё")
        elif y_meta[:, j].sum() == len(y_meta):
            print(f"  ⚠ Метка {lbl} = 1 во всех примерах")

    X_train, X_test, y_train, y_test = train_test_split(
        X_meta, y_meta, test_size=0.2, random_state=42)

    base = lgb.LGBMClassifier(n_estimators=100, max_depth=5,
                                learning_rate=0.1, random_state=42, verbose=-1)
    meta_model = MultiOutputClassifier(base)
    meta_model.fit(X_train, y_train)

    y_pred = meta_model.predict(X_test)
    macro_f1 = f1_score(y_test, y_pred, average="macro", zero_division=0)
    overall_acc = accuracy_score(y_test, y_pred)
    print(f"\nMETA-MODEL EVALUATION (regression):")
    print(f"  Overall accuracy: {overall_acc:.3f}")
    print(f"  Macro F1:         {macro_f1:.3f}")

    models_dir = ROOT / "models"
    models_dir.mkdir(exist_ok=True)
    joblib.dump({
        "model": meta_model,
        "feature_names": META_FEATURES_REG,
        "label_names": LABEL_COLS_REG,
        "task_type": "regression",
    }, models_dir / "meta_model_regression.pkl")
    print(f"\n✓ Saved → {models_dir / 'meta_model_regression.pkl'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
