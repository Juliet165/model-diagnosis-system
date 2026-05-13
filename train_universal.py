"""
Обучение ОДНОЙ универсальной мета-модели на все 8 типов задач.

Идея:
  - объединяем все 8 labeled_data_*.csv по схеме «outer join»
  - получаем universal feature space (~130 признаков, NaN там где признак
    не применим для данного типа задачи)
  - добавляем one-hot маркер task_type (8 признаков)
  - универсальное пространство меток (~32 уникальные проблемы)
  - LightGBM × 32 головы (MultiOutputClassifier) учится на всём вместе
  - на инференсе backend замаскирует выходы — оставит только метки,
    релевантные для типа задачи

Преимущества:
  - истинно универсальная модель (одна функция)
  - трансферное обучение для общих меток (overfitting, underfitting и др.)
  - легко расширяется на новые типы задач
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import os
os.environ["MPLCONFIGDIR"] = "/tmp/mpl"

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier, MultiOutputRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (f1_score, accuracy_score, hamming_loss,
                              brier_score_loss, mean_absolute_error)
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Импортируем feature/label лейблы каждого пайплайна
# Бинарная — берём списки из обученной модели
_BIN_PKL = ROOT / "models" / "meta_model.pkl"
_bin_data = joblib.load(_BIN_PKL)
FEATURES_BIN = list(_bin_data.get("feature_names",
                                    _bin_data.get("features", [])))
LABELS_BIN = list(_bin_data.get("label_names",
                                  _bin_data.get("labels", [])))
if not FEATURES_BIN or not LABELS_BIN:
    raise RuntimeError(f"Не удалось извлечь features/labels из {_BIN_PKL}: "
                        f"keys={list(_bin_data.keys())}")
print(f"Binary features: {len(FEATURES_BIN)}, labels: {len(LABELS_BIN)}")

from src.multitask.multiclass_pipeline import META_FEATURES_MC, LABEL_COLS_MC
from src.multitask.regression_pipeline import META_FEATURES_REG, LABEL_COLS_REG
from src.multitask.multilabel_pipeline import META_FEATURES_ML, LABEL_COLS_ML
from src.multitask.timeseries_pipeline import META_FEATURES_TS, LABEL_COLS_TS
from src.multitask.clustering_pipeline import META_FEATURES_CL, LABEL_COLS_CL
from src.multitask.ranking_pipeline import META_FEATURES_RK, LABEL_COLS_RK
from src.multitask.anomaly_pipeline import META_FEATURES_AD, LABEL_COLS_AD

from src.multitask.multi_expert_labelers import (
    EXPERT_FACTORIES, get_experts, aggregate_experts,
)
from load_real_automl import load_and_label as load_real_data


TASK_TYPES = ["binary", "multiclass", "regression", "multilabel",
               "timeseries", "clustering", "ranking", "anomaly"]

TASK_FEATURES = {
    "binary":     FEATURES_BIN,
    "multiclass": META_FEATURES_MC,
    "regression": META_FEATURES_REG,
    "multilabel": META_FEATURES_ML,
    "timeseries": META_FEATURES_TS,
    "clustering": META_FEATURES_CL,
    "ranking":    META_FEATURES_RK,
    "anomaly":    META_FEATURES_AD,
}

TASK_LABELS = {
    "binary":     LABELS_BIN,
    "multiclass": LABEL_COLS_MC,
    "regression": LABEL_COLS_REG,
    "multilabel": LABEL_COLS_ML,
    "timeseries": LABEL_COLS_TS,
    "clustering": LABEL_COLS_CL,
    "ranking":    LABEL_COLS_RK,
    "anomaly":    LABEL_COLS_AD,
}

CSV_PATH = {
    "binary":     ROOT / "results" / "labeled_data.csv",
    "multiclass": ROOT / "results" / "labeled_data_multiclass.csv",
    "regression": ROOT / "results" / "labeled_data_regression.csv",
    "multilabel": ROOT / "results" / "labeled_data_multilabel.csv",
    "timeseries": ROOT / "results" / "labeled_data_timeseries.csv",
    "clustering": ROOT / "results" / "labeled_data_clustering.csv",
    "ranking":    ROOT / "results" / "labeled_data_ranking.csv",
    "anomaly":    ROOT / "results" / "labeled_data_anomaly.csv",
}


def main():
    print("=" * 70)
    print("UNIVERSAL META-MODEL TRAINING (одна модель на все 8 типов задач)")
    print("=" * 70)

    # ── 1. Объединяем все labeled_data ───────────────────────────────────────
    universal_features = []  # список всех уникальных признаков из 8 пайплайнов
    seen = set()
    for tt in TASK_TYPES:
        for f in TASK_FEATURES[tt]:
            if f not in seen:
                universal_features.append(f); seen.add(f)

    universal_labels = []
    seen = set()
    for tt in TASK_TYPES:
        for l in TASK_LABELS[tt]:
            if l not in seen:
                universal_labels.append(l); seen.add(l)

    task_type_columns = [f"task_type__{t}" for t in TASK_TYPES]

    print(f"\nUniversal feature space: {len(universal_features)} признаков")
    print(f"  + One-hot task_type:   {len(task_type_columns)} признаков")
    print(f"  ─────────────────────────────")
    print(f"  ИТОГО признаков: {len(universal_features) + len(task_type_columns)}")
    print(f"\nUniversal label space: {len(universal_labels)} меток (объединение)")

    # Какие метки применимы к какому типу задачи (нужно при инференсе
    # для маскирования и при обучении — чтобы метки чужих типов = 0)
    task_to_label_idx = {
        tt: [universal_labels.index(l) for l in TASK_LABELS[tt]]
        for tt in TASK_TYPES
    }

    # ── 2. Сборка датасета: синтетика + реальные AutoML данные ─────────────
    # Стратегия: для типов где есть EXPERT_FACTORIES — переразмечаем multi-expert
    # (5 экспертов с разной логикой). Для остальных — оставляем rule-based.
    # Получаем soft (среднее) и hard (majority vote) метки одновременно.
    print("\nLoading & merging labeled_data + real AutoML…")
    all_rows = []

    # 2a. Синтетические данные (8 типов задач)
    for tt in TASK_TYPES:
        path = CSV_PATH[tt]
        if not path.exists():
            print(f"  ✗ {path.name} не найден — пропускаем {tt}")
            continue
        df = pd.read_csv(path)
        feats_present = [f for f in TASK_FEATURES[tt] if f in df.columns]
        n_missing_f = len(TASK_FEATURES[tt]) - len(feats_present)
        if n_missing_f:
            print(f"  ⚠ {tt}: {n_missing_f} признаков отсутствуют в synth-CSV")

        # Если для типа есть multi-expert factory — переразмечаем
        use_experts = tt in EXPERT_FACTORIES
        if use_experts:
            experts = get_experts(tt, reference_df=df)
        else:
            experts = None

        for _, row in df.iterrows():
            new_row = {}
            for f in feats_present:
                new_row[f] = row[f]
            for ttp in TASK_TYPES:
                new_row[f"task_type__{ttp}"] = 1.0 if ttp == tt else 0.0

            if use_experts:
                agg = aggregate_experts(row.to_dict(), experts, mode="all")
                for l_ in TASK_LABELS[tt]:
                    if l_ in agg:
                        new_row[l_] = agg[l_]["hard"]
                        new_row[f"soft__{l_}"] = agg[l_]["soft"]
            else:
                for l_ in TASK_LABELS[tt]:
                    if l_ in df.columns:
                        v = int(row[l_])
                        new_row[l_] = v
                        new_row[f"soft__{l_}"] = float(v)

            for l_ in universal_labels:
                if l_ not in new_row:
                    new_row[l_] = 0
                if f"soft__{l_}" not in new_row:
                    new_row[f"soft__{l_}"] = 0.0
            new_row["__task_type"] = tt
            new_row["__source"] = "synthetic"
            all_rows.append(new_row)

    n_synth = len(all_rows)
    print(f"  Synthetic: {n_synth} examples loaded & relabeled (multi-expert)")

    # 2b. Реальные AutoML данные (binary, multiclass, regression — где есть EXPERT_FACTORIES)
    real_csv = ROOT / "data" / "raw" / "metrics_automl.csv"
    if real_csv.exists():
        try:
            real_per_type = load_real_data(
                real_csv, save_dir=None, verbose=False,
            )
            for tt, df_real in real_per_type.items():
                if tt not in TASK_TYPES:
                    continue
                feats_present = [f for f in TASK_FEATURES[tt] if f in df_real.columns]
                added = 0
                for _, row in df_real.iterrows():
                    # Пропускаем если ВСЕ ключевые признаки NaN
                    if all(pd.isna(row.get(f, np.nan)) for f in feats_present[:5]):
                        continue
                    new_row = {}
                    for f in feats_present:
                        new_row[f] = row[f]
                    for ttp in TASK_TYPES:
                        new_row[f"task_type__{ttp}"] = 1.0 if ttp == tt else 0.0
                    for l_ in TASK_LABELS[tt]:
                        if l_ in df_real.columns:
                            new_row[l_] = int(row[l_])
                            new_row[f"soft__{l_}"] = float(row.get(f"soft__{l_}", row[l_]))
                    for l_ in universal_labels:
                        if l_ not in new_row:
                            new_row[l_] = 0
                        if f"soft__{l_}" not in new_row:
                            new_row[f"soft__{l_}"] = 0.0
                    new_row["__task_type"] = tt
                    new_row["__source"] = "real_automl"
                    all_rows.append(new_row)
                    added += 1
                print(f"  Real AutoML ({tt}): +{added} examples")
        except Exception as e:
            print(f"  ⚠ Не удалось загрузить real AutoML: {e}")
    else:
        print(f"  (Real AutoML CSV not found at {real_csv} — skipping)")

    df_uni = pd.DataFrame(all_rows)
    print(f"\n✓ Объединённый датасет: {df_uni.shape}")
    print(df_uni.groupby(["__task_type", "__source"]).size().to_string())

    # ── 3. Подготовка X, Y ──────────────────────────────────────────────────
    feature_cols_full = universal_features + task_type_columns
    # Признаки которых нет в каком-то столбце CSV — заполняем NaN (LightGBM понимает)
    for col in feature_cols_full:
        if col not in df_uni.columns:
            df_uni[col] = np.nan

    X = df_uni[feature_cols_full].astype(float).values
    Y = df_uni[universal_labels].astype(int).values

    # Soft labels (для регрессионной модели)
    soft_cols = [f"soft__{l}" for l in universal_labels]
    for c in soft_cols:
        if c not in df_uni.columns:
            df_uni[c] = 0.0
    Y_soft = df_uni[soft_cols].astype(float).values
    print(f"\nX shape: {X.shape},  Y(hard): {Y.shape},  Y(soft): {Y_soft.shape}")

    # Проверка вырожденных меток (для CalibratedClassifierCV cv=3 нужно >= 6
    # положительных и >= 6 отрицательных примеров на метку)
    MIN_SUPPORT = 6
    valid_label_idx = []
    for j, lbl in enumerate(universal_labels):
        s = Y[:, j].sum()
        n_neg = len(Y) - s
        if s < MIN_SUPPORT or n_neg < MIN_SUPPORT:
            print(f"  ⚠ метка {lbl}: support={s}/{len(Y)} — недостаточно для калибровки (нужно ≥{MIN_SUPPORT})")
            continue
        valid_label_idx.append(j)
    valid_labels = [universal_labels[j] for j in valid_label_idx]
    Y = Y[:, valid_label_idx]
    Y_soft = Y_soft[:, valid_label_idx]
    task_to_label_idx = {
        tt: [valid_labels.index(l) for l in TASK_LABELS[tt] if l in valid_labels]
        for tt in TASK_TYPES
    }
    print(f"\nВалидных меток после фильтрации: {len(valid_labels)}")

    # ── 4. Train / Test split со стратификацией по task_type ───────────────
    task_idx = df_uni["__task_type"].values
    src_idx = df_uni["__source"].values
    Xtr, Xte, Ytr, Yte, Ytr_s, Yte_s, ttr, tte, str_, ste = train_test_split(
        X, Y, Y_soft, task_idx, src_idx,
        test_size=0.2, random_state=42, stratify=task_idx)

    # ── 5a. HARD model (классификация на majority vote) ────────────────────
    # CalibratedClassifierCV даёт калиброванные плавные вероятности.
    print(f"\n[HARD model] MultiOutputClassifier("
          f"CalibratedClassifierCV(LightGBM) × {len(valid_labels)} heads)...")
    lgbm = lgb.LGBMClassifier(n_estimators=200, max_depth=6,
                                learning_rate=0.05, random_state=42,
                                n_jobs=1, verbose=-1)
    base = CalibratedClassifierCV(lgbm, method="sigmoid", cv=3)
    model_hard = MultiOutputClassifier(base, n_jobs=1)
    model_hard.fit(Xtr, Ytr)

    # ── 5b. SOFT model (регрессия на средних метках экспертов) ─────────────
    # Регрессор предсказывает значение в [0, 1] — естественно плавно,
    # без необходимости постфакт-калибровки.
    print(f"\n[SOFT model] MultiOutputRegressor(LightGBM × {len(valid_labels)} heads)...")
    lgbm_r = lgb.LGBMRegressor(n_estimators=200, max_depth=6,
                                 learning_rate=0.05, random_state=42,
                                 n_jobs=1, verbose=-1)
    model_soft = MultiOutputRegressor(lgbm_r, n_jobs=1)
    model_soft.fit(Xtr, Ytr_s)

    # ── 6. Оценка ───────────────────────────────────────────────────────────
    print("\n" + "─" * 60)
    print("EVALUATION")
    print("─" * 60)

    # 6a. HARD model — классификация
    Y_pred = model_hard.predict(Xte)
    overall_acc = accuracy_score(Yte, Y_pred)
    macro_f1 = f1_score(Yte, Y_pred, average="macro", zero_division=0)
    micro_f1 = f1_score(Yte, Y_pred, average="micro", zero_division=0)
    h_loss = hamming_loss(Yte, Y_pred)
    print(f"\n[HARD] Общие метрики (классификация):")
    print(f"  Subset accuracy: {overall_acc:.3f}")
    print(f"  Macro F1:        {macro_f1:.3f}")
    print(f"  Micro F1:        {micro_f1:.3f}")
    print(f"  Hamming loss:    {h_loss:.3f}")

    print(f"\n[HARD] По типам задач (только применимые метки с support > 0):")
    for tt in TASK_TYPES:
        mask = tte == tt
        if mask.sum() == 0:
            continue
        idx = task_to_label_idx[tt]
        if not idx:
            continue
        applicable = [i for i in idx if Yte[mask][:, i].sum() > 0]
        if not applicable:
            continue
        f1 = f1_score(Yte[mask][:, applicable], Y_pred[mask][:, applicable],
                       average="macro", zero_division=0)
        acc = accuracy_score(Yte[mask][:, applicable], Y_pred[mask][:, applicable])
        print(f"  {tt:12s}: n={mask.sum():4d}, applicable={len(applicable)}/{len(idx)} labels, "
              f"acc={acc:.3f}, macro F1={f1:.3f}")

    # 6b. SOFT model — регрессия + threshold для классификации
    Y_pred_soft = np.clip(model_soft.predict(Xte), 0.0, 1.0)
    Y_pred_soft_bin = (Y_pred_soft > 0.5).astype(int)

    mae = mean_absolute_error(Yte_s, Y_pred_soft)
    brier = np.mean((Y_pred_soft - Yte_s) ** 2)
    overall_acc_s = accuracy_score(Yte, Y_pred_soft_bin)
    macro_f1_s = f1_score(Yte, Y_pred_soft_bin, average="macro", zero_division=0)
    print(f"\n[SOFT] Общие метрики (регрессия → threshold 0.5):")
    print(f"  MAE на soft labels: {mae:.4f}")
    print(f"  Brier score:        {brier:.4f}")
    print(f"  Subset accuracy:    {overall_acc_s:.3f}")
    print(f"  Macro F1:           {macro_f1_s:.3f}")

    # Распределение soft predictions (плавность!)
    pct_mid = ((Y_pred_soft > 0.15) & (Y_pred_soft < 0.85)).mean() * 100
    pct_pure = ((Y_pred_soft < 0.05) | (Y_pred_soft > 0.95)).mean() * 100
    print(f"  Промежуточные (0.15..0.85): {pct_mid:.1f}%")
    print(f"  Уверенные (<0.05 или >0.95): {pct_pure:.1f}%")

    # 6c. Сравнение источников: synthetic vs real (по ПРИМЕНИМЫМ меткам)
    # Учитываем только метки которые применимы к типу задачи И имеют support>0
    print(f"\n[Сравнение источников данных в test, по применимым меткам]:")
    for src in ["synthetic", "real_automl"]:
        m = ste == src
        if m.sum() == 0:
            continue
        # Для каждого type считаем F1 по его меткам отдельно, потом усредняем
        per_type_f1_h, per_type_f1_s = [], []
        for tt in TASK_TYPES:
            mtt = m & (tte == tt)
            if mtt.sum() == 0:
                continue
            idx = task_to_label_idx[tt]
            if not idx:
                continue
            applicable_idx = [i for i in idx if Yte[mtt][:, i].sum() > 0]
            if not applicable_idx:
                continue
            f1h = f1_score(Yte[mtt][:, applicable_idx],
                            Y_pred[mtt][:, applicable_idx],
                            average="macro", zero_division=0)
            f1s = f1_score(Yte[mtt][:, applicable_idx],
                            Y_pred_soft_bin[mtt][:, applicable_idx],
                            average="macro", zero_division=0)
            per_type_f1_h.append(f1h); per_type_f1_s.append(f1s)
        if per_type_f1_h:
            print(f"  {src:12s}: n={m.sum():4d}, "
                  f"hard F1={np.mean(per_type_f1_h):.3f}, soft F1={np.mean(per_type_f1_s):.3f}")

    # ── 7. Сохранение ───────────────────────────────────────────────────────
    out_path_hard = ROOT / "models" / "meta_model_universal.pkl"
    out_path_soft = ROOT / "models" / "meta_model_universal_soft.pkl"
    out_path_hard.parent.mkdir(exist_ok=True)

    common_metadata = {
        "feature_names": feature_cols_full,
        "label_names": valid_labels,
        "task_types": TASK_TYPES,
        "task_features": TASK_FEATURES,
        "task_labels": {tt: [l for l in TASK_LABELS[tt] if l in valid_labels]
                         for tt in TASK_TYPES},
        "task_type_columns": task_type_columns,
        "universal_features": universal_features,
    }

    joblib.dump({
        "model": model_hard, "kind": "classifier",
        "version": "universal_v3_multiexpert_hard",
        **common_metadata,
    }, out_path_hard)
    print(f"\n✓ Saved HARD → {out_path_hard}")

    joblib.dump({
        "model": model_soft, "kind": "regressor",
        "version": "universal_v3_multiexpert_soft",
        **common_metadata,
    }, out_path_soft)
    print(f"✓ Saved SOFT → {out_path_soft}")

    df_uni.to_csv(ROOT / "results" / "labeled_data_universal.csv", index=False)
    print(f"✓ Объединённый датасет → results/labeled_data_universal.csv")
    print("=" * 70)


if __name__ == "__main__":
    main()
