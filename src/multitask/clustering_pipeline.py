"""
Pipeline для кластеризации (без учителя).

5 проблем:
  1. poor_separation        — низкий silhouette
  2. overlapping_clusters   — высокий Davies-Bouldin (>1.5)
  3. suboptimal_k           — слабый Calinski-Harabasz относительно ожидаемого
  4. imbalanced_clusters    — большой std размеров кластеров
  5. too_many_singletons    — самый маленький кластер < 1% от выборки
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd


META_FEATURES_CL = [
    "silhouette", "davies_bouldin", "calinski_harabasz",
    "inertia",
    "n_clusters", "n_samples", "n_features",
    "samples_per_cluster_ratio",
    "cluster_size_mean", "cluster_size_std", "cluster_size_cv",
    "smallest_cluster_pct", "largest_cluster_pct",
    "cluster_size_imbalance",
    "noise_pct",
    "ch_per_sample",
]

LABEL_COLS_CL = [
    "poor_separation", "overlapping_clusters",
    "suboptimal_k", "imbalanced_clusters", "too_many_singletons",
]


def compute_metrics_cl(silhouette, davies_bouldin, calinski_harabasz,
                        inertia, labels, n_features):
    """
    silhouette / davies_bouldin / calinski_harabasz / inertia — уже вычислены sklearn.
    labels — массив меток кластеров (с -1 для шума у DBSCAN).
    """
    labels = np.asarray(labels)
    n_samples = len(labels)
    noise_mask = labels == -1
    noise_pct = float(noise_mask.mean()) if n_samples else 0.0
    real_labels = labels[~noise_mask]
    n_clusters = len(np.unique(real_labels)) if len(real_labels) else 0

    if n_clusters > 0:
        sizes = pd.Series(real_labels).value_counts().values.astype(float)
        size_mean = float(sizes.mean())
        size_std = float(sizes.std()) if len(sizes) > 1 else 0.0
        size_cv = size_std / size_mean if size_mean > 0 else 0.0
        smallest_pct = float(sizes.min() / n_samples)
        largest_pct = float(sizes.max() / n_samples)
        imbalance = float(sizes.min() / sizes.max()) if sizes.max() > 0 else 1.0
    else:
        size_mean = size_std = size_cv = 0.0
        smallest_pct = largest_pct = imbalance = 0.0

    return {
        "silhouette": float(silhouette),
        "davies_bouldin": float(davies_bouldin),
        "calinski_harabasz": float(calinski_harabasz),
        "inertia": float(inertia),
        "n_clusters": float(n_clusters),
        "n_samples": float(n_samples),
        "n_features": float(n_features),
        "samples_per_cluster_ratio": float(n_samples / n_clusters) if n_clusters else 0.0,
        "cluster_size_mean": size_mean,
        "cluster_size_std": size_std,
        "cluster_size_cv": size_cv,
        "smallest_cluster_pct": smallest_pct,
        "largest_cluster_pct": largest_pct,
        "cluster_size_imbalance": imbalance,
        "noise_pct": noise_pct,
        "ch_per_sample": float(calinski_harabasz / n_samples) if n_samples else 0.0,
    }


def label_problems_cl(meta: dict,
                       thr_silhouette=0.30,
                       thr_db=1.50,
                       thr_ch_per_sample=0.5,
                       thr_size_cv=1.20,
                       thr_smallest_pct=0.01):
    return {
        "poor_separation": int(meta["silhouette"] < thr_silhouette),
        "overlapping_clusters": int(meta["davies_bouldin"] > thr_db),
        "suboptimal_k": int(meta["ch_per_sample"] < thr_ch_per_sample),
        "imbalanced_clusters": int(meta["cluster_size_cv"] > thr_size_cv),
        "too_many_singletons": int(0 < meta["smallest_cluster_pct"] < thr_smallest_pct),
    }


PROBLEM_INFO_CL = {
    "poor_separation": {
        "description": "Низкий Silhouette — кластеры плохо отделены друг от друга в пространстве признаков.",
        "recommendation": "Уменьшите размерность (PCA/UMAP), используйте robust scaling, попробуйте другую метрику расстояния или меньшее K.",
    },
    "overlapping_clusters": {
        "description": "Davies-Bouldin > 1.5 — кластеры пересекаются (внутрикластерные расстояния сравнимы с межкластерными).",
        "recommendation": "Попробуйте плотностные методы (DBSCAN, HDBSCAN) или пересмотрите количество кластеров.",
    },
    "suboptimal_k": {
        "description": "Низкий Calinski-Harabasz относительно размера выборки — текущий K не оптимален.",
        "recommendation": "Используйте elbow method, gap statistic или silhouette analysis для подбора числа кластеров.",
    },
    "imbalanced_clusters": {
        "description": "Высокий коэффициент вариации размеров кластеров — один-два кластера доминируют.",
        "recommendation": "Балансировка через KMeans++, специальные методы (Spherical KMeans), переход к иерархической кластеризации.",
    },
    "too_many_singletons": {
        "description": "Есть очень маленькие кластеры (<1%) — возможно, это выбросы, а не реальные группы.",
        "recommendation": "Объединить мелкие кластеры с ближайшими, либо рассматривать их как аномалии.",
    },
}
