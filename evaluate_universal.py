"""
Детальная оценка обученной универсальной мета-модели.
Генерирует:
  - сводную таблицу метрик по каждой метке (precision, recall, F1, ROC-AUC, support)
  - таблицу метрик по каждому типу задачи
  - 5-fold cross-validation
  - визуализации (F1 по меткам, F1 по типам, confusion для самых частых меток)
  - Markdown-отчёт для вставки в диплом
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (precision_score, recall_score, f1_score,
                                accuracy_score, hamming_loss, roc_auc_score,
                                confusion_matrix)
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    print("=" * 70)
    print("EVALUATION: Universal Meta-Model")
    print("=" * 70)

    # ── 1. Загружаем модель и данные ────────────────────────────────────────
    pkl = joblib.load(ROOT / "models" / "meta_model_universal.pkl")
    model = pkl["model"]
    feature_names = pkl["feature_names"]
    label_names = pkl["label_names"]
    task_labels = pkl["task_labels"]

    print(f"\nModel: {len(feature_names)} features, {len(label_names)} labels")
    print(f"Tasks: {list(task_labels.keys())}")

    df = pd.read_csv(ROOT / "results" / "labeled_data_universal.csv")
    print(f"Dataset: {df.shape}")

    # Восстанавливаем feature matrix (NaN там где признак отсутствует)
    X = df[feature_names].astype(float).values
    Y = df[label_names].astype(int).values
    task_idx = df["__task_type"].values

    # Тот же split что и в train_universal.py
    Xtr, Xte, Ytr, Yte, ttr, tte = train_test_split(
        X, Y, task_idx, test_size=0.2, random_state=42, stratify=task_idx)
    print(f"\nTrain/Test: {len(Xtr)} / {len(Xte)}")

    Y_pred = model.predict(Xte)

    # ── 2. ОБЩИЕ метрики ────────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("ОБЩИЕ МЕТРИКИ (весь test, multi-label)")
    print("─" * 70)
    overall = {
        "subset_accuracy": accuracy_score(Yte, Y_pred),
        "hamming_loss": hamming_loss(Yte, Y_pred),
        "f1_macro": f1_score(Yte, Y_pred, average="macro", zero_division=0),
        "f1_micro": f1_score(Yte, Y_pred, average="micro", zero_division=0),
        "f1_weighted": f1_score(Yte, Y_pred, average="weighted", zero_division=0),
        "precision_macro": precision_score(Yte, Y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(Yte, Y_pred, average="macro", zero_division=0),
    }
    for k, v in overall.items():
        print(f"  {k:20s}: {v:.4f}")

    # ── 3. По каждой МЕТКЕ ──────────────────────────────────────────────────
    print("\n" + "─" * 70)
    print("ПО КАЖДОЙ МЕТКЕ (всего {} меток)".format(len(label_names)))
    print("─" * 70)
    rows = []
    # Пробабилити матрица для ROC-AUC
    proba_list = model.predict_proba(Xte)
    P = np.array([p[:, 1] if p.shape[1] > 1 else p[:, 0] for p in proba_list]).T

    for j, lbl in enumerate(label_names):
        y_true = Yte[:, j]; y_pred_j = Y_pred[:, j]; y_proba_j = P[:, j]
        support = int(y_true.sum())
        if support == 0 or support == len(y_true):
            row = dict(label=lbl, support=support,
                       precision=np.nan, recall=np.nan, f1=np.nan, roc_auc=np.nan,
                       accuracy=accuracy_score(y_true, y_pred_j))
        else:
            row = dict(
                label=lbl, support=support,
                precision=precision_score(y_true, y_pred_j, zero_division=0),
                recall=recall_score(y_true, y_pred_j, zero_division=0),
                f1=f1_score(y_true, y_pred_j, zero_division=0),
                roc_auc=roc_auc_score(y_true, y_proba_j),
                accuracy=accuracy_score(y_true, y_pred_j),
            )
        rows.append(row)

    df_per_label = pd.DataFrame(rows).sort_values("support", ascending=False)
    print(df_per_label.to_string(index=False, float_format="%.3f"))

    # ── 4. По каждому ТИПУ ЗАДАЧИ ───────────────────────────────────────────
    print("\n" + "─" * 70)
    print("ПО ТИПУ ЗАДАЧИ (с маскированием — только применимые метки)")
    print("─" * 70)
    rows_t = []
    for tt in sorted(set(tte)):
        mask = tte == tt
        if mask.sum() == 0:
            continue
        applicable = task_labels.get(tt, [])
        idx = [label_names.index(l) for l in applicable if l in label_names]
        if not idx:
            continue
        Yte_sub = Yte[mask][:, idx]
        Yp_sub = Y_pred[mask][:, idx]
        rows_t.append({
            "task_type": tt,
            "n_test_examples": int(mask.sum()),
            "n_labels": len(idx),
            "subset_accuracy": accuracy_score(Yte_sub, Yp_sub),
            "hamming_loss": hamming_loss(Yte_sub, Yp_sub),
            "f1_macro": f1_score(Yte_sub, Yp_sub, average="macro", zero_division=0),
            "f1_micro": f1_score(Yte_sub, Yp_sub, average="micro", zero_division=0),
            "precision_macro": precision_score(Yte_sub, Yp_sub, average="macro", zero_division=0),
            "recall_macro": recall_score(Yte_sub, Yp_sub, average="macro", zero_division=0),
        })
    df_per_task = pd.DataFrame(rows_t)
    print(df_per_task.to_string(index=False, float_format="%.3f"))

    # ── 5. 5-fold cross-validation ──────────────────────────────────────────
    print("\n" + "─" * 70)
    print("5-FOLD CROSS-VALIDATION (на всём датасете)")
    print("─" * 70)
    cv_scores = {"f1_macro": [], "f1_micro": [], "subset_accuracy": [],
                  "hamming_loss": [], "precision_macro": [], "recall_macro": []}
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    base = lgb.LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                random_state=42, n_jobs=1, verbose=-1)
    for fold, (tr, te) in enumerate(kf.split(X), 1):
        # Удаляем вырожденные метки в train (если в одном из folds они вырождены)
        Yt = Y[tr]; valid = []
        for j in range(Y.shape[1]):
            if 0 < Yt[:, j].sum() < len(Yt):
                valid.append(j)
        m = MultiOutputClassifier(base, n_jobs=1)
        m.fit(X[tr], Yt[:, valid])
        Yp_te = m.predict(X[te])
        Yt_te = Y[te][:, valid]
        cv_scores["f1_macro"].append(f1_score(Yt_te, Yp_te, average="macro", zero_division=0))
        cv_scores["f1_micro"].append(f1_score(Yt_te, Yp_te, average="micro", zero_division=0))
        cv_scores["subset_accuracy"].append(accuracy_score(Yt_te, Yp_te))
        cv_scores["hamming_loss"].append(hamming_loss(Yt_te, Yp_te))
        cv_scores["precision_macro"].append(precision_score(Yt_te, Yp_te, average="macro", zero_division=0))
        cv_scores["recall_macro"].append(recall_score(Yt_te, Yp_te, average="macro", zero_division=0))
        print(f"  fold {fold}: f1_macro={cv_scores['f1_macro'][-1]:.3f}, "
              f"acc={cv_scores['subset_accuracy'][-1]:.3f}")
    print(f"\n  Mean ± Std:")
    for m, vals in cv_scores.items():
        print(f"    {m:20s}: {np.mean(vals):.4f} ± {np.std(vals):.4f}")

    # ── 6. Сохранение CSV ───────────────────────────────────────────────────
    out_dir = ROOT / "results" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)

    df_per_label.to_csv(out_dir / "per_label_metrics.csv", index=False)
    df_per_task.to_csv(out_dir / "per_task_metrics.csv", index=False)
    pd.DataFrame([overall]).to_csv(out_dir / "overall_metrics.csv", index=False)
    cv_df = pd.DataFrame({m: [np.mean(vals), np.std(vals)] for m, vals in cv_scores.items()},
                          index=["mean", "std"]).T
    cv_df.to_csv(out_dir / "cv_metrics.csv")
    print(f"\n✓ Saved CSV → {out_dir}/")

    # ── 7. Визуализации ─────────────────────────────────────────────────────
    plt.rcParams["font.family"] = "DejaVu Sans"

    # 7.1 F1 по меткам (горизонтальный barplot)
    fig, ax = plt.subplots(figsize=(10, 9))
    df_plot = df_per_label.dropna(subset=["f1"]).sort_values("f1", ascending=True)
    ax.barh(df_plot["label"], df_plot["f1"], color="#f5c800", edgecolor="#1a1a1a")
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("F1-score", fontsize=11)
    ax.set_title("F1-score по каждой метке (универсальная мета-модель)",
                  fontsize=12, fontweight="bold")
    for i, (lbl, f1, supp) in enumerate(zip(df_plot["label"], df_plot["f1"], df_plot["support"])):
        ax.text(f1 + 0.01, i, f"{f1:.2f} (n={supp})", va="center", fontsize=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "f1_per_label.png", dpi=130, bbox_inches="tight")
    plt.close()

    # 7.2 F1 по типам задач
    fig, ax = plt.subplots(figsize=(10, 5))
    df_t = df_per_task.sort_values("f1_macro", ascending=True)
    y = np.arange(len(df_t))
    ax.barh(y - 0.18, df_t["f1_macro"], height=0.36, label="Macro F1",
             color="#f5c800", edgecolor="#1a1a1a")
    ax.barh(y + 0.18, df_t["subset_accuracy"], height=0.36, label="Subset accuracy",
             color="#3a3a3a", edgecolor="#1a1a1a")
    ax.set_yticks(y); ax.set_yticklabels(df_t["task_type"])
    ax.set_xlim(0, 1.05); ax.set_xlabel("Score")
    ax.set_title("Качество универсальной мета-модели по типам задач",
                  fontsize=12, fontweight="bold")
    for i, (m, a, n) in enumerate(zip(df_t["f1_macro"],
                                         df_t["subset_accuracy"],
                                         df_t["n_test_examples"])):
        ax.text(m + 0.01, i - 0.18, f"{m:.2f}", va="center", fontsize=8)
        ax.text(a + 0.01, i + 0.18, f"{a:.2f}", va="center", fontsize=8)
    ax.legend(loc="lower right")
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "metrics_per_task.png", dpi=130, bbox_inches="tight")
    plt.close()

    # 7.3 ROC-AUC по меткам где он определён
    fig, ax = plt.subplots(figsize=(10, 9))
    df_roc = df_per_label.dropna(subset=["roc_auc"]).sort_values("roc_auc", ascending=True)
    colors = ["#c44545" if r < 0.7 else "#e6bb00" if r < 0.85 else "#6db86d"
                for r in df_roc["roc_auc"]]
    ax.barh(df_roc["label"], df_roc["roc_auc"], color=colors, edgecolor="#1a1a1a")
    ax.axvline(0.5, color="#888", linestyle=":", linewidth=1)
    ax.set_xlim(0, 1.05); ax.set_xlabel("ROC-AUC")
    ax.set_title("ROC-AUC по каждой метке (универсальная мета-модель)",
                  fontsize=12, fontweight="bold")
    for i, (lbl, r) in enumerate(zip(df_roc["label"], df_roc["roc_auc"])):
        ax.text(r + 0.01, i, f"{r:.3f}", va="center", fontsize=8)
    ax.grid(axis="x", linestyle=":", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_dir / "roc_auc_per_label.png", dpi=130, bbox_inches="tight")
    plt.close()

    print(f"✓ Saved figures → {out_dir}/*.png")

    # ── 8. Markdown-отчёт ───────────────────────────────────────────────────
    md_lines = ["# Метрики универсальной мета-модели", "",
                "## Общая оценка (test 20%, n={})".format(len(Xte)), ""]
    for k, v in overall.items():
        md_lines.append(f"- **{k}**: {v:.4f}")

    md_lines.append("\n## По типам задач\n")
    md_lines.append("| Тип задачи | Test n | Меток | Subset Acc | Macro F1 | Micro F1 | Hamming |")
    md_lines.append("|------------|--------|-------|------------|----------|----------|---------|")
    for _, r in df_per_task.iterrows():
        md_lines.append(
            f"| {r['task_type']} | {int(r['n_test_examples'])} | {int(r['n_labels'])} | "
            f"{r['subset_accuracy']:.3f} | {r['f1_macro']:.3f} | "
            f"{r['f1_micro']:.3f} | {r['hamming_loss']:.4f} |")

    md_lines.append("\n## По меткам (отсортировано по support)\n")
    md_lines.append("| Метка | Support | Precision | Recall | F1 | ROC-AUC |")
    md_lines.append("|-------|---------|-----------|--------|------|---------|")
    for _, r in df_per_label.iterrows():
        p = f"{r['precision']:.3f}" if pd.notna(r['precision']) else "—"
        rc = f"{r['recall']:.3f}" if pd.notna(r['recall']) else "—"
        f1 = f"{r['f1']:.3f}" if pd.notna(r['f1']) else "—"
        roc = f"{r['roc_auc']:.3f}" if pd.notna(r['roc_auc']) else "—"
        md_lines.append(f"| {r['label']} | {int(r['support'])} | {p} | {rc} | {f1} | {roc} |")

    md_lines.append("\n## 5-fold Cross-Validation\n")
    md_lines.append("| Метрика | Mean | Std |")
    md_lines.append("|---------|------|-----|")
    for m, vals in cv_scores.items():
        md_lines.append(f"| {m} | {np.mean(vals):.4f} | {np.std(vals):.4f} |")

    (out_dir / "REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"✓ Markdown report → {out_dir}/REPORT.md")
    print("\n" + "=" * 70)
    print("DONE — см. results/metrics/")
    print("=" * 70)


if __name__ == "__main__":
    main()
