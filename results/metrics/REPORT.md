# Метрики универсальной мета-модели

## Общая оценка (test 20%, n=1229)

- **subset_accuracy**: 0.9764
- **hamming_loss**: 0.0008
- **f1_macro**: 0.9920
- **f1_micro**: 0.9914
- **f1_weighted**: 0.9914
- **precision_macro**: 0.9902
- **recall_macro**: 0.9943

## По типам задач

| Тип задачи | Test n | Меток | Subset Acc | Macro F1 | Micro F1 | Hamming |
|------------|--------|-------|------------|----------|----------|---------|
| anomaly | 36 | 5 | 1.000 | 1.000 | 1.000 | 0.0000 |
| binary | 437 | 5 | 0.959 | 0.945 | 0.979 | 0.0082 |
| clustering | 106 | 4 | 0.972 | 0.990 | 0.987 | 0.0071 |
| multiclass | 239 | 5 | 0.992 | 0.988 | 0.993 | 0.0017 |
| multilabel | 38 | 5 | 1.000 | 1.000 | 1.000 | 0.0000 |
| ranking | 81 | 5 | 0.988 | 0.995 | 0.995 | 0.0025 |
| regression | 98 | 5 | 0.980 | 0.795 | 0.994 | 0.0061 |
| timeseries | 194 | 5 | 0.985 | 0.997 | 0.997 | 0.0031 |

## По меткам (отсортировано по support)

| Метка | Support | Precision | Recall | F1 | ROC-AUC |
|-------|---------|-----------|--------|------|---------|
| low_precision | 245 | 0.976 | 0.988 | 0.982 | 0.998 |
| poor_fit | 228 | 1.000 | 0.996 | 0.998 | 1.000 |
| high_relative_error | 200 | 0.990 | 0.995 | 0.993 | 1.000 |
| overfitting | 164 | 0.994 | 0.994 | 0.994 | 1.000 |
| high_residual_variance | 140 | 1.000 | 1.000 | 1.000 | 1.000 |
| low_recall | 102 | 1.000 | 0.980 | 0.990 | 1.000 |
| not_better_than_naive | 78 | 1.000 | 1.000 | 1.000 | 1.000 |
| autocorrelated_residuals | 74 | 1.000 | 0.986 | 0.993 | 1.000 |
| underfitting | 70 | 1.000 | 0.943 | 0.971 | 0.999 |
| low_macro_f1 | 70 | 0.986 | 1.000 | 0.993 | 1.000 |
| poor_separation | 46 | 0.958 | 1.000 | 0.979 | 1.000 |
| popularity_bias | 45 | 1.000 | 1.000 | 1.000 | 1.000 |
| overlapping_clusters | 38 | 1.000 | 1.000 | 1.000 | 1.000 |
| weak_minority_labels | 34 | 1.000 | 1.000 | 1.000 | 1.000 |
| suboptimal_k | 32 | 0.970 | 1.000 | 0.985 | 1.000 |
| class_imbalance_issue | 32 | 0.941 | 1.000 | 0.970 | 1.000 |
| low_ndcg | 21 | 1.000 | 1.000 | 1.000 | 1.000 |
| low_precision_at_k | 21 | 1.000 | 0.952 | 0.976 | 1.000 |
| low_exact_match | 16 | 1.000 | 1.000 | 1.000 | 1.000 |
| low_recall_at_k | 16 | 1.000 | 1.000 | 1.000 | 1.000 |
| contamination_mismatch | 15 | 1.000 | 1.000 | 1.000 | 1.000 |
| missed_anomalies | 13 | 1.000 | 1.000 | 1.000 | 1.000 |
| label_imbalance | 11 | 1.000 | 1.000 | 1.000 | 1.000 |
| high_false_alarm_rate | 11 | 1.000 | 1.000 | 1.000 | 1.000 |
| severe_class_imbalance | 9 | 0.900 | 1.000 | 0.947 | 1.000 |
| poor_minority_class | 9 | 1.000 | 1.000 | 1.000 | 1.000 |
| too_many_singletons | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| low_pr_auc | 3 | 1.000 | 1.000 | 1.000 | 1.000 |
| low_coverage | 1 | 1.000 | 1.000 | 1.000 | 1.000 |

## 5-fold Cross-Validation

| Метрика | Mean | Std |
|---------|------|-----|
| f1_macro | 0.9846 | 0.0049 |
| f1_micro | 0.9913 | 0.0010 |
| subset_accuracy | 0.9759 | 0.0022 |
| hamming_loss | 0.0009 | 0.0001 |
| precision_macro | 0.9867 | 0.0036 |
| recall_macro | 0.9847 | 0.0096 |