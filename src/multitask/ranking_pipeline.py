"""
Pipeline для задач ранжирования / рекомендаций.

Входные метрики: NDCG@K, MAP, MRR, Precision@K, Recall@K, Coverage, Gini.

5 проблем:
  1. low_ndcg               — NDCG@K ниже порога
  2. popularity_bias        — топ доминируют немногие популярные элементы (Gini высокий)
  3. low_coverage           — модель использует малую долю каталога
  4. low_recall_at_k        — мало релевантных в топ-K
  5. low_precision_at_k     — мало релевантных среди возвращённых
"""
from __future__ import annotations
import warnings
warnings.filterwarnings("ignore")

import numpy as np


META_FEATURES_RK = [
    "ndcg_at_k", "map_score", "mrr",
    "precision_at_k", "recall_at_k", "f1_at_k",
    "hit_rate_at_k",
    "coverage", "gini_inequality",
    "k", "num_users", "num_items",
    "avg_relevant_per_user",
    "items_per_user_ratio",
    "popularity_skew",
    "long_tail_pct",
]

LABEL_COLS_RK = [
    "low_ndcg", "popularity_bias", "low_coverage",
    "low_recall_at_k", "low_precision_at_k",
]


def compute_metrics_rk(ndcg, map_score, mrr,
                        precision_at_k, recall_at_k, hit_rate,
                        coverage, gini,
                        k, num_users, num_items,
                        avg_relevant=1.0,
                        popularity_skew=0.0,
                        long_tail_pct=0.5):
    f1_k = (2 * precision_at_k * recall_at_k /
             (precision_at_k + recall_at_k)) if (precision_at_k + recall_at_k) > 0 else 0.0
    return {
        "ndcg_at_k": float(ndcg),
        "map_score": float(map_score),
        "mrr": float(mrr),
        "precision_at_k": float(precision_at_k),
        "recall_at_k": float(recall_at_k),
        "f1_at_k": float(f1_k),
        "hit_rate_at_k": float(hit_rate),
        "coverage": float(coverage),
        "gini_inequality": float(gini),
        "k": float(k),
        "num_users": float(num_users),
        "num_items": float(num_items),
        "avg_relevant_per_user": float(avg_relevant),
        "items_per_user_ratio": float(num_items / num_users) if num_users else 0.0,
        "popularity_skew": float(popularity_skew),
        "long_tail_pct": float(long_tail_pct),
    }


def label_problems_rk(meta: dict,
                       thr_ndcg=0.30,
                       thr_gini=0.70,
                       thr_coverage=0.30,
                       thr_recall=0.20,
                       thr_precision=0.10):
    return {
        "low_ndcg": int(meta["ndcg_at_k"] < thr_ndcg),
        "popularity_bias": int(meta["gini_inequality"] > thr_gini),
        "low_coverage": int(meta["coverage"] < thr_coverage),
        "low_recall_at_k": int(meta["recall_at_k"] < thr_recall),
        "low_precision_at_k": int(meta["precision_at_k"] < thr_precision),
    }


PROBLEM_INFO_RK = {
    "low_ndcg": {
        "description": "NDCG@K ниже порога — модель плохо упорядочивает релевантные элементы в топе.",
        "recommendation": "Использовать learning-to-rank (LambdaMART, RankNet), добавить признаки релевантности, обучать с pairwise/listwise loss.",
    },
    "popularity_bias": {
        "description": "Высокий индекс Джини — рекомендации доминируют немногими популярными элементами.",
        "recommendation": "Применить дебиасинг (IPS, обратные веса популярности), добавить explore-стратегию, факторизация с регуляризацией по непопулярным элементам.",
    },
    "low_coverage": {
        "description": "Низкое покрытие каталога — модель рекомендует только малую часть товаров/контента.",
        "recommendation": "Diversity-aware ranking, MMR (Maximal Marginal Relevance), бандиты для исследования каталога.",
    },
    "low_recall_at_k": {
        "description": "Мало релевантных элементов попадает в топ-K — модель не находит нужные пользователю.",
        "recommendation": "Увеличить K на этапе кандидат-генерации, улучшить эмбеддинги пользователей/предметов, использовать ANN-поиск.",
    },
    "low_precision_at_k": {
        "description": "Низкая Precision@K — много нерелевантных элементов среди рекомендаций.",
        "recommendation": "Добавить фильтрацию по бизнес-правилам, обучить ранкер второго уровня (re-ranker), персонализированные пороги.",
    },
}
