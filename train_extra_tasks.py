"""
Единый скрипт обучения мета-моделей для 5 дополнительных типов задач:
multilabel, timeseries, clustering, ranking, anomaly.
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
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, accuracy_score
import lightgbm as lgb

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


# ═══════════════════════════════════════════════════════════════════════════════
# 1. MULTILABEL CLASSIFICATION
# ═══════════════════════════════════════════════════════════════════════════════
def build_multilabel_dataset():
    from src.multitask.multilabel_pipeline import (META_FEATURES_ML, LABEL_COLS_ML,
                                                     compute_metrics_ml, label_problems_ml)
    from sklearn.datasets import make_multilabel_classification
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.multiclass import OneVsRestClassifier

    print("\n[multilabel] generating data...")
    rows = []
    rng = 0
    for n_labels in [3, 5, 8, 12]:
        for n_samples in [800, 1500, 2500]:
            for n_features in [10, 20]:
                X, Y = make_multilabel_classification(
                    n_samples=n_samples, n_features=n_features,
                    n_classes=n_labels, n_labels=max(1, n_labels // 3),
                    random_state=rng, allow_unlabeled=False,
                )
                rng += 1
                Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.3, random_state=42)

                for name, model_cls, params in [
                    ("LR_weak",   LogisticRegression, dict(C=0.01, max_iter=50)),
                    ("LR_normal", LogisticRegression, dict(C=1.0, max_iter=500)),
                    ("DT_weak",   DecisionTreeClassifier, dict(max_depth=2)),
                    ("DT_normal", DecisionTreeClassifier, dict(max_depth=10, random_state=42)),
                    ("DT_overfit",DecisionTreeClassifier, dict(max_depth=None, random_state=42)),
                    ("RF_weak",   RandomForestClassifier, dict(n_estimators=10, max_depth=2, random_state=42)),
                    ("RF_normal", RandomForestClassifier, dict(n_estimators=100, max_depth=8, random_state=42)),
                    ("RF_overfit",RandomForestClassifier, dict(n_estimators=200, max_depth=None, random_state=42)),
                ]:
                    try:
                        if name.startswith("LR"):
                            clf = OneVsRestClassifier(model_cls(**params))
                        else:
                            clf = model_cls(**params)
                        clf.fit(Xtr, Ytr)
                        Ytr_pred = clf.predict(Xtr)
                        Yte_pred = clf.predict(Xte)
                        meta = compute_metrics_ml(Ytr, Ytr_pred, Yte, Yte_pred,
                                                    dataset_size=len(X), num_features=X.shape[1])
                        labels = label_problems_ml(meta)
                        rows.append({"dataset": f"synth_{n_labels}lbl_{n_samples}", "model": name,
                                      **meta, **labels})
                    except Exception:
                        pass
    df = pd.DataFrame(rows)
    return df, META_FEATURES_ML, LABEL_COLS_ML


# ═══════════════════════════════════════════════════════════════════════════════
# 2. TIME SERIES FORECASTING
# ═══════════════════════════════════════════════════════════════════════════════
def build_timeseries_dataset():
    from src.multitask.timeseries_pipeline import (META_FEATURES_TS, LABEL_COLS_TS,
                                                     compute_metrics_ts, label_problems_ts)
    from sklearn.linear_model import LinearRegression, Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

    def gen_series(n=300, trend=0.05, season_amp=2.0, season_period=12,
                    noise_std=1.0, ar1=0.0, seed=0):
        rng = np.random.default_rng(seed)
        t = np.arange(n)
        y = trend * t + season_amp * np.sin(2 * np.pi * t / season_period)
        e = rng.normal(0, noise_std, n)
        if ar1 != 0:
            for i in range(1, n):
                e[i] = ar1 * e[i - 1] + e[i] * (1 - abs(ar1))
        return y + e

    def make_lag_features(y, lags=(1, 7, 14, 28)):
        X = []
        for lag in lags:
            X.append(np.r_[np.full(lag, y[0]), y[:-lag]])
        return np.column_stack(X)

    print("\n[timeseries] generating data...")
    rows = []
    seed = 0
    for n in [200, 400, 600]:
        for trend in [0.0, 0.02, 0.05]:
            for season_amp in [0.0, 1.0, 3.0]:
                for noise in [0.5, 2.0, 5.0]:
                    for ar1 in [0.0, 0.5]:
                        y = gen_series(n=n, trend=trend, season_amp=season_amp,
                                        noise_std=noise, ar1=ar1, seed=seed)
                        seed += 1
                        h = max(20, n // 6)
                        y_train, y_test = y[:-h], y[-h:]

                        Xfeat = make_lag_features(y, lags=(1, 7, 14))
                        Xtr, Xte = Xfeat[:-h], Xfeat[-h:]

                        for mname, model in [
                            ("LinReg", LinearRegression()),
                            ("Ridge_strong", Ridge(alpha=100.0)),
                            ("RF_weak", RandomForestRegressor(n_estimators=10, max_depth=2, random_state=42)),
                            ("RF_normal", RandomForestRegressor(n_estimators=100, max_depth=8, random_state=42)),
                            ("GB", GradientBoostingRegressor(n_estimators=100, random_state=42)),
                            ("Naive_repeat", "naive"),
                        ]:
                            try:
                                if model == "naive":
                                    y_pred = np.full_like(y_test, y_train[-1])
                                else:
                                    model.fit(Xtr, y_train)
                                    y_pred = model.predict(Xte)
                                meta = compute_metrics_ts(y_train, y_test, y_pred,
                                                            num_features=Xtr.shape[1])
                                labels = label_problems_ts(meta)
                                rows.append({"dataset": f"ts_n{n}_t{trend}_s{season_amp}_no{noise}_ar{ar1}",
                                              "model": mname, **meta, **labels})
                            except Exception:
                                pass
    df = pd.DataFrame(rows)
    return df, META_FEATURES_TS, LABEL_COLS_TS


# ═══════════════════════════════════════════════════════════════════════════════
# 3. CLUSTERING
# ═══════════════════════════════════════════════════════════════════════════════
def build_clustering_dataset():
    from src.multitask.clustering_pipeline import (META_FEATURES_CL, LABEL_COLS_CL,
                                                     compute_metrics_cl, label_problems_cl)
    from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
    from sklearn.datasets import (make_blobs, make_moons, make_circles,
                                    load_iris, load_wine, load_digits)
    from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                                    calinski_harabasz_score)
    from sklearn.preprocessing import StandardScaler

    print("\n[clustering] generating data...")
    datasets = []
    rng = 0
    # blobs (разная сложность)
    for n_samples in [500, 1000, 2000]:
        for std in [0.5, 1.0, 2.0, 4.0]:
            for centers in [3, 5, 8]:
                X, _ = make_blobs(n_samples=n_samples, n_features=8,
                                    centers=centers, cluster_std=std, random_state=rng)
                datasets.append((f"blobs_{centers}_{n_samples}_std{std}", X))
                rng += 1
    # moons / circles (плохие для KMeans)
    for noise in [0.05, 0.1, 0.3]:
        Xm, _ = make_moons(n_samples=1000, noise=noise, random_state=rng); rng += 1
        datasets.append((f"moons_n{noise}", Xm))
        Xc, _ = make_circles(n_samples=1000, noise=noise, factor=0.5, random_state=rng); rng += 1
        datasets.append((f"circles_n{noise}", Xc))
    # реальные
    for nm, ld in [("iris", load_iris), ("wine_real", load_wine), ("digits", load_digits)]:
        d = ld()
        datasets.append((nm, StandardScaler().fit_transform(d.data)))

    rows = []
    for ds_name, X in datasets:
        Xs = StandardScaler().fit_transform(X) if "iris" not in ds_name else X
        for k in [2, 3, 5, 8, 12]:
            try:
                km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(Xs)
                lab = km.labels_
                if len(np.unique(lab)) < 2:
                    continue
                meta = compute_metrics_cl(
                    silhouette=silhouette_score(Xs, lab),
                    davies_bouldin=davies_bouldin_score(Xs, lab),
                    calinski_harabasz=calinski_harabasz_score(Xs, lab),
                    inertia=km.inertia_, labels=lab, n_features=X.shape[1])
                labels_p = label_problems_cl(meta)
                rows.append({"dataset": ds_name, "model": f"KMeans_k{k}", **meta, **labels_p})
            except Exception:
                pass
            try:
                ac = AgglomerativeClustering(n_clusters=k).fit(Xs)
                lab = ac.labels_
                if len(np.unique(lab)) < 2:
                    continue
                meta = compute_metrics_cl(
                    silhouette=silhouette_score(Xs, lab),
                    davies_bouldin=davies_bouldin_score(Xs, lab),
                    calinski_harabasz=calinski_harabasz_score(Xs, lab),
                    inertia=0.0, labels=lab, n_features=X.shape[1])
                labels_p = label_problems_cl(meta)
                rows.append({"dataset": ds_name, "model": f"Agglo_k{k}", **meta, **labels_p})
            except Exception:
                pass
        try:
            for eps in [0.3, 0.5, 1.0]:
                db = DBSCAN(eps=eps, min_samples=5).fit(Xs)
                lab = db.labels_
                if len(np.unique(lab[lab != -1])) < 2:
                    continue
                mask = lab != -1
                if mask.sum() < 10:
                    continue
                meta = compute_metrics_cl(
                    silhouette=silhouette_score(Xs[mask], lab[mask]),
                    davies_bouldin=davies_bouldin_score(Xs[mask], lab[mask]),
                    calinski_harabasz=calinski_harabasz_score(Xs[mask], lab[mask]),
                    inertia=0.0, labels=lab, n_features=X.shape[1])
                labels_p = label_problems_cl(meta)
                rows.append({"dataset": ds_name, "model": f"DBSCAN_eps{eps}", **meta, **labels_p})
        except Exception:
            pass

    df = pd.DataFrame(rows)
    return df, META_FEATURES_CL, LABEL_COLS_CL


# ═══════════════════════════════════════════════════════════════════════════════
# 4. RANKING / RECOMMENDATION
# ═══════════════════════════════════════════════════════════════════════════════
def build_ranking_dataset():
    """Симулируем разнообразные ranking-сценарии и считаем метрики."""
    from src.multitask.ranking_pipeline import (META_FEATURES_RK, LABEL_COLS_RK,
                                                  compute_metrics_rk, label_problems_rk)

    print("\n[ranking] simulating recommendation scenarios...")

    def simulate(num_users, num_items, k, model_quality, popularity_skew_factor, seed=0):
        rng = np.random.default_rng(seed)
        # популярность по power-law
        item_pop = (1.0 / (np.arange(1, num_items + 1) ** popularity_skew_factor))
        item_pop /= item_pop.sum()

        # для каждого пользователя есть случайные релевантные предметы
        avg_rel = max(1, int(rng.integers(1, 10)))
        all_relevant = []
        for u in range(num_users):
            rel = rng.choice(num_items, size=min(avg_rel, num_items), replace=False)
            all_relevant.append(set(rel))

        # рекомендатель: выбирает топ-K с вероятностью пропорционально
        # (popularity^(1-quality) × релевантность^quality)
        ndcgs, maps, mrrs, precs, recalls, hits = [], [], [], [], [], []
        all_recommended_items = set()

        for u in range(num_users):
            rel = all_relevant[u]
            scores_relevance = np.array([1.0 if i in rel else 0.0 for i in range(num_items)])
            scores_pop = item_pop / item_pop.max()
            mix_quality = model_quality
            scores = mix_quality * scores_relevance + (1 - mix_quality) * scores_pop
            scores = scores + rng.normal(0, 0.1, size=num_items)

            top = np.argsort(scores)[::-1][:k]
            all_recommended_items.update(top.tolist())

            # NDCG@K
            dcg = 0.0
            idcg = 0.0
            for rank_pos, item in enumerate(top, start=1):
                if item in rel:
                    dcg += 1.0 / np.log2(rank_pos + 1)
            for rank_pos in range(1, min(k, len(rel)) + 1):
                idcg += 1.0 / np.log2(rank_pos + 1)
            ndcg = dcg / idcg if idcg > 0 else 0.0
            ndcgs.append(ndcg)

            # AP@K
            hits_count = 0; ap_sum = 0.0
            for rank_pos, item in enumerate(top, start=1):
                if item in rel:
                    hits_count += 1
                    ap_sum += hits_count / rank_pos
            ap = ap_sum / min(k, len(rel)) if rel else 0.0
            maps.append(ap)

            # MRR
            rr = 0.0
            for rank_pos, item in enumerate(top, start=1):
                if item in rel:
                    rr = 1.0 / rank_pos
                    break
            mrrs.append(rr)

            n_rel_in_top = sum(1 for it in top if it in rel)
            precs.append(n_rel_in_top / k)
            recalls.append(n_rel_in_top / len(rel) if rel else 0.0)
            hits.append(1.0 if n_rel_in_top > 0 else 0.0)

        coverage = len(all_recommended_items) / num_items
        # Gini для популярности
        sorted_p = np.sort(item_pop); n = len(sorted_p)
        cum = np.cumsum(sorted_p) / sorted_p.sum()
        gini = float((n + 1 - 2 * np.sum(cum)) / n)

        return compute_metrics_rk(
            ndcg=np.mean(ndcgs), map_score=np.mean(maps), mrr=np.mean(mrrs),
            precision_at_k=np.mean(precs), recall_at_k=np.mean(recalls),
            hit_rate=np.mean(hits), coverage=coverage, gini=gini,
            k=k, num_users=num_users, num_items=num_items,
            avg_relevant=avg_rel, popularity_skew=popularity_skew_factor,
            long_tail_pct=float(np.sum(item_pop < 1.0 / num_items) / num_items),
        )

    rows = []
    seed = 0
    for num_users in [100, 300, 500]:
        for num_items in [100, 500, 1000]:
            for k in [5, 10, 20]:
                for quality in [0.0, 0.2, 0.5, 0.8, 1.0]:  # от случайного до идеального
                    for skew in [0.5, 1.0, 1.5]:
                        try:
                            meta = simulate(num_users, num_items, k, quality, skew, seed=seed)
                            seed += 1
                            from src.multitask.ranking_pipeline import label_problems_rk
                            labels = label_problems_rk(meta)
                            rows.append({"dataset": f"sim_q{quality}_sk{skew}",
                                          "model": f"u{num_users}_i{num_items}_k{k}",
                                          **meta, **labels})
                        except Exception:
                            pass

    df = pd.DataFrame(rows)
    from src.multitask.ranking_pipeline import META_FEATURES_RK, LABEL_COLS_RK
    return df, META_FEATURES_RK, LABEL_COLS_RK


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════════════════
def build_anomaly_dataset():
    from src.multitask.anomaly_pipeline import (META_FEATURES_AD, LABEL_COLS_AD,
                                                  compute_metrics_ad, label_problems_ad)
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import LocalOutlierFactor
    from sklearn.svm import OneClassSVM
    from sklearn.datasets import make_blobs, make_classification

    print("\n[anomaly] generating data...")
    rows = []
    rng = 0
    for n_samples in [500, 1000, 2000]:
        for contamination in [0.02, 0.05, 0.1, 0.2]:
            for n_features in [5, 10, 20]:
                rng_s = np.random.default_rng(rng); rng += 1
                # Нормальные точки + аномалии-выбросы
                X_normal, _ = make_blobs(n_samples=int(n_samples * (1 - contamination)),
                                            n_features=n_features, centers=1,
                                            cluster_std=1.0, random_state=rng)
                rng += 1
                X_anom = rng_s.uniform(low=-8, high=8,
                                          size=(int(n_samples * contamination), n_features))
                X = np.vstack([X_normal, X_anom])
                y_true = np.concatenate([np.zeros(len(X_normal)), np.ones(len(X_anom))]).astype(int)
                idx = rng_s.permutation(len(X))
                X = X[idx]; y_true = y_true[idx]

                for mname, model_factory in [
                    ("IsoForest_correct", lambda: IsolationForest(contamination=contamination, random_state=42)),
                    ("IsoForest_wrong",   lambda: IsolationForest(contamination=0.5, random_state=42)),
                    ("IsoForest_low",     lambda: IsolationForest(contamination=0.01, random_state=42)),
                    ("LOF",               lambda: LocalOutlierFactor(n_neighbors=20, contamination=contamination)),
                    ("OCSVM",             lambda: OneClassSVM(nu=contamination, kernel="rbf", gamma="scale")),
                ]:
                    try:
                        model = model_factory()
                        if mname.startswith("LOF"):
                            y_p = model.fit_predict(X)
                            score = -model.negative_outlier_factor_
                        else:
                            model.fit(X)
                            y_p = model.predict(X)
                            try:
                                score = -model.score_samples(X)
                            except Exception:
                                score = -model.decision_function(X)
                        y_pred = (y_p == -1).astype(int)
                        cont_est = float(y_pred.mean())
                        meta = compute_metrics_ad(y_true, y_pred, score,
                                                    contamination_est=cont_est,
                                                    num_features=n_features)
                        labels = label_problems_ad(meta)
                        rows.append({"dataset": f"ad_n{n_samples}_c{contamination}_f{n_features}",
                                      "model": mname, **meta, **labels})
                    except Exception:
                        pass

    df = pd.DataFrame(rows)
    return df, META_FEATURES_AD, LABEL_COLS_AD


# ═══════════════════════════════════════════════════════════════════════════════
# Общая функция обучения и сохранения
# ═══════════════════════════════════════════════════════════════════════════════
def train_and_save(df, feature_names, label_names, task_type):
    print(f"\n[{task_type}] dataset shape={df.shape}")
    if len(df) == 0:
        print(f"  ✗ No examples for {task_type} — skipping")
        return

    # Удаляем NaN
    df = df.dropna(subset=feature_names + label_names).reset_index(drop=True)

    print(f"  Label distribution:")
    for lbl in label_names:
        cnt = int(df[lbl].sum())
        print(f"    {lbl:30s}: {cnt:4d} / {len(df)}  ({cnt/len(df)*100:5.1f}%)")

    X = df[feature_names].values
    Y = df[label_names].values

    # Если у какой-то метки только один класс — обучение mlb упадёт. Удалим её:
    valid_label_mask = []
    for j, lbl in enumerate(label_names):
        if 0 < Y[:, j].sum() < len(Y):
            valid_label_mask.append(j)
        else:
            print(f"  ⚠ Метка {lbl} вырождена ({int(Y[:,j].sum())}/{len(Y)}) — исключена из обучения")
    valid_labels = [label_names[j] for j in valid_label_mask]
    if not valid_labels:
        print(f"  ✗ Все метки вырождены для {task_type}!")
        return
    Y = Y[:, valid_label_mask]

    Xtr, Xte, Ytr, Yte = train_test_split(X, Y, test_size=0.2, random_state=42)

    base = lgb.LGBMClassifier(n_estimators=100, max_depth=5,
                                learning_rate=0.1, random_state=42, verbose=-1)
    meta_model = MultiOutputClassifier(base)
    meta_model.fit(Xtr, Ytr)
    y_pred = meta_model.predict(Xte)
    macro_f1 = f1_score(Yte, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(Yte, y_pred)
    print(f"  Test accuracy: {acc:.3f},  Macro F1: {macro_f1:.3f}")

    out_csv = ROOT / "results" / f"labeled_data_{task_type}.csv"
    out_csv.parent.mkdir(exist_ok=True)
    df.to_csv(out_csv, index=False)

    out_pkl = ROOT / "models" / f"meta_model_{task_type}.pkl"
    out_pkl.parent.mkdir(exist_ok=True)
    joblib.dump({
        "model": meta_model,
        "feature_names": feature_names,
        "label_names": valid_labels,
        "task_type": task_type,
    }, out_pkl)
    print(f"  ✓ Saved → {out_pkl.name}, {out_csv.name}")


def main():
    print("=" * 70)
    print("EXTRA TASK TYPES — META-ML TRAINING")
    print("=" * 70)

    builders = [
        ("multilabel", build_multilabel_dataset),
        ("timeseries", build_timeseries_dataset),
        ("clustering", build_clustering_dataset),
        ("ranking",    build_ranking_dataset),
        ("anomaly",    build_anomaly_dataset),
    ]
    for name, fn in builders:
        try:
            df, feats, labs = fn()
            train_and_save(df, feats, labs, name)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"  ✗ {name} build failed: {e}")
    print("\n" + "=" * 70)
    print("DONE")
    print("=" * 70)


if __name__ == "__main__":
    main()
