# -*- coding: utf-8 -*-
"""
Главный скрипт для запуска полного пайплайна META-ML системы
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from src.data_preparation import DatasetPreparator, load_sklearn_breast_cancer
from src.base_models import BaseModelTrainer
from src.feature_engineering import MetaFeatureEngineer
from src.labeling import RuleBasedLabeler
from src.meta_model import MetaModelTrainer
from src.evaluation import MetaModelEvaluator


def main():
    """Главная функция запуска пайплайна"""
    
    print("="*80)
    print("META-ML: Automated ML Model Quality Diagnostics System")
    print("="*80)
    print()
    
    # ========================================================================
    # ЭТАП 1: ПОДГОТОВКА ДАТАСЕТОВ
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 1: DATA PREPARATION")
    print("="*80)
    
    preparator = DatasetPreparator(data_dir='data/raw', output_dir='data/processed')
    
    # Конфигурация датасетов
    dataset_configs = [
        {
            'filepath': 'data/raw/data-3.csv',
            'target_column': 'diagnosis',
            'name': 'breast_cancer'
        },
        {
            'filepath': 'data/raw/Titanic-Dataset.csv',
            'target_column': 'Survived',
            'name': 'titanic'
        },
        {
            'filepath': 'data/raw/WineQT.csv',
            'target_column': 'quality',
            'name': 'wine_quality'
        },
        {
            'filepath': 'data/raw/adult.csv',
            'target_column': 'income',
            'name': 'adult_income'
        },
        {
            'filepath': 'data/raw/heart.csv',
            'target_column': 'target',
            'name': 'heart_disease'
        },
        {
            'filepath': 'data/raw/UCI_Credit_Card.csv',
            'target_column': 'default.payment.next.month',
            'name': 'credit_default'
        },
        {
            'filepath': 'data/raw/bank.csv',
            'target_column': 'deposit',
            'name': 'bank_marketing'
        }
    ]
    
    # Датасеты уже загружены в data/raw/
    print("\nUsing datasets from data/raw/")
    
    # Подготовка всех датасетов
    prepared_datasets = preparator.prepare_all_datasets(dataset_configs)
    
    if len(prepared_datasets) == 0:
        print("\n✗ No datasets prepared. Please add datasets to data/raw/")
        print("  and configure them in dataset_configs in main.py")
        return
    
    print(f"\n✓ Total datasets prepared: {len(prepared_datasets)}")
    
    # ========================================================================
    # ЭТАП 2: ОБУЧЕНИЕ БАЗОВЫХ МОДЕЛЕЙ
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 2: TRAINING BASE MODELS")
    print("="*80)
    
    trainer = BaseModelTrainer()
    model_results = trainer.train_all_models(prepared_datasets)
    
    if len(model_results) == 0:
        print("\n✗ No models trained successfully")
        return
    
    print(f"\n✓ Total models trained: {len(model_results)}")
    
    # ========================================================================
    # ЭТАП 3: ФОРМИРОВАНИЕ МЕТА-ПРИЗНАКОВ
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 3: FEATURE ENGINEERING")
    print("="*80)
    
    engineer = MetaFeatureEngineer()
    meta_features_df = engineer.create_meta_features(model_results)
    
    print(f"\n✓ Meta-features created: {len(meta_features_df)} samples, "
          f"{len(engineer.get_feature_names())} features")
    
    # Сохранение мета-признаков
    meta_features_path = Path('results/meta_features.csv')
    meta_features_path.parent.mkdir(parents=True, exist_ok=True)
    meta_features_df.to_csv(meta_features_path, index=False)
    print(f"✓ Meta-features saved to {meta_features_path}")
    
    # ========================================================================
    # ЭТАП 4: ГЕНЕРАЦИЯ РАЗМЕТКИ (RULE-BASED)
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 4: LABEL GENERATION")
    print("="*80)
    
    labeler = RuleBasedLabeler(
        overfitting_threshold=0.1,
        underfitting_threshold=0.6,
        low_recall_threshold=0.6,
        low_precision_threshold=0.6,
        imbalance_recall_threshold=0.6
    )
    
    labeled_df = labeler.generate_labels(meta_features_df)
    
    # Статистика по меткам
    labeler.print_label_statistics(labeled_df)
    
    # Сохранение размеченных данных
    labeled_path = Path('results/labeled_data.csv')
    labeled_df.to_csv(labeled_path, index=False)
    print(f"✓ Labeled data saved to {labeled_path}")
    
    # ========================================================================
    # ЭТАП 5: ОБУЧЕНИЕ МЕТА-МОДЕЛИ
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 5: META-MODEL TRAINING")
    print("="*80)
    
    meta_trainer = MetaModelTrainer(model_dir='models')
    
    feature_cols = engineer.get_feature_names()
    label_cols = labeler.get_label_columns()
    
    # Подготовка данных
    X_train, X_test, y_train, y_test = meta_trainer.prepare_data(
        labeled_df, 
        feature_cols, 
        label_cols,
        test_size=0.2,
        random_state=42
    )
    
    print(f"Train set: {len(X_train)} samples")
    print(f"Test set:  {len(X_test)} samples")
    
    # Обучение
    meta_trainer.train(X_train, y_train)
    
    # ========================================================================
    # ЭТАП 6: ОЦЕНКА МЕТА-МОДЕЛИ
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 6: META-MODEL EVALUATION")
    print("="*80)
    
    # Оценка качества
    metrics = meta_trainer.evaluate(X_test, y_test)
    
    # Предсказания для анализа
    y_pred = meta_trainer.predict(X_test)
    
    # Важность признаков
    importance_df = meta_trainer.get_feature_importance()
    
    # Сохранение модели
    meta_trainer.save_model('meta_model.pkl')
    
    # ========================================================================
    # ЭТАП 7: ВИЗУАЛИЗАЦИЯ И ОТЧЁТЫ
    # ========================================================================
    print("\n" + "="*80)
    print("STAGE 7: VISUALIZATION AND REPORTING")
    print("="*80)
    
    evaluator = MetaModelEvaluator(results_dir='results')
    
    # Графики
    print("\nGenerating visualizations...")
    evaluator.plot_feature_importance(importance_df, top_n=15)
    evaluator.plot_confusion_matrices(y_test, y_pred, label_cols)
    evaluator.plot_metrics_comparison(metrics)
    
    # Отчёт
    print("\nGenerating evaluation report...")
    evaluator.generate_report(metrics, importance_df, y_test, y_pred, label_cols)
    
    # Анализ предсказаний
    evaluator.analyze_predictions(X_test, y_test, y_pred, label_cols, feature_cols)
    
    # ========================================================================
    # ЗАВЕРШЕНИЕ
    # ========================================================================
    print("\n" + "="*80)
    print("PIPELINE COMPLETED SUCCESSFULLY")
    print("="*80)
    print("\nResults saved to:")
    print("  - results/meta_features.csv")
    print("  - results/labeled_data.csv")
    print("  - results/evaluation_report.txt")
    print("  - results/feature_importance.png")
    print("  - results/confusion_matrices.png")
    print("  - results/metrics_comparison.png")
    print("  - models/meta_model.pkl")
    print("\n" + "="*80)
    
    # ========================================================================
    # ПРИМЕР ИСПОЛЬЗОВАНИЯ МОДЕЛИ
    # ========================================================================
    print("\n" + "="*80)
    print("EXAMPLE: DIAGNOSING A NEW MODEL")
    print("="*80)
    
    # Берём первый пример из тестовой выборки
    example_features = {
        feat: X_test[0, i] for i, feat in enumerate(feature_cols)
    }
    
    diagnosis = meta_trainer.diagnose_model(example_features)
    
    print("\nExample model diagnosis:")
    print(f"  Status: {diagnosis['status']}")
    print(f"  Message: {diagnosis['message']}")
    print(f"  Number of issues: {diagnosis['num_issues']}")
    print("\nDetected problems:")
    for problem, detected in diagnosis.items():
        if problem not in ['status', 'message', 'num_issues']:
            status = "✓ YES" if detected else "✗ NO"
            print(f"  {problem:25s}: {status}")
    
    print("\n" + "="*80)


if __name__ == '__main__':
    main()
