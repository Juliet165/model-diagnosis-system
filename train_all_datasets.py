#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Обучение META-ML модели на всех доступных датасетах
С сэмплированием больших датасетов для ускорения
"""

import matplotlib
matplotlib.use('Agg')  # Отключаем интерактивный режим

import pandas as pd
import numpy as np
from pathlib import Path
from src.data_preparation import DatasetPreparator
from src.base_models import BaseModelTrainer
from src.feature_engineering import MetaFeatureEngineer
from src.labeling import RuleBasedLabeler
from src.meta_model import MetaModelTrainer

def main():
    print("=" * 80)
    print("META-ML: Training with ALL Datasets (Optimized)")
    print("=" * 80)
    print()
    
    # Конфигурация датасетов с сэмплированием для больших
    dataset_configs = [
        # ── Быстрые датасеты (используем полностью) ─────────────────────────
        {'filepath': 'data/raw/breast_cancer_sklearn.csv', 'target_column': 'target', 'name': 'breast_cancer', 'sample_size': None},
        {'filepath': 'data/raw/WineQT.csv', 'target_column': 'quality', 'name': 'wine_quality', 'sample_size': None},
        {'filepath': 'data/raw/heart.csv', 'target_column': 'target', 'name': 'heart_disease', 'sample_size': None},
        {'filepath': 'data/raw/diabetes.csv', 'target_column': 'Outcome', 'name': 'diabetes', 'sample_size': None},
        {'filepath': 'data/raw/Titanic-Dataset.csv', 'target_column': 'Survived', 'name': 'titanic', 'sample_size': None,
         'drop_columns': ['PassengerId', 'Name', 'Ticket', 'Cabin']},
        {'filepath': 'data/raw/WA_Fn-UseC_-HR-Employee-Attrition.csv', 'target_column': 'Attrition', 'name': 'hr_attrition', 'sample_size': None,
         'drop_columns': ['EmployeeNumber', 'EmployeeCount', 'Over18', 'StandardHours']},
        # ── Средние датасеты ─────────────────────────────────────────────────
        {'filepath': 'data/raw/fetal_health.csv', 'target_column': 'fetal_health', 'name': 'fetal_health', 'sample_size': None},
        {'filepath': 'data/raw/healthcare-dataset-stroke-data.csv', 'target_column': 'stroke', 'name': 'stroke_prediction', 'sample_size': None,
         'drop_columns': ['id']},
        {'filepath': 'data/raw/spambase.csv', 'target_column': 'spam', 'name': 'spambase', 'sample_size': None},
        # ── Большие датасеты (сэмплируем для ускорения) ──────────────────────
        {'filepath': 'data/raw/UCI_Credit_Card.csv', 'target_column': 'default.payment.next.month', 'name': 'credit_default', 'sample_size': 5000},
        {'filepath': 'data/raw/bank.csv', 'target_column': 'deposit', 'name': 'bank_marketing', 'sample_size': 3000},
        {'filepath': 'data/raw/mushrooms.csv', 'target_column': 'class', 'name': 'mushrooms', 'sample_size': 3000},
        {'filepath': 'data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv', 'target_column': 'Churn', 'name': 'churn', 'sample_size': None},
        {'filepath': 'data/raw/adult.csv', 'target_column': 'income', 'name': 'adult_income', 'sample_size': 5000},
        {'filepath': 'data/raw/online_shoppers_intention.csv', 'target_column': 'Revenue', 'name': 'online_shoppers', 'sample_size': 5000},
    ]
    
    # ========================================================================
    # STAGE 1: DATA PREPARATION
    # ========================================================================
    print("=" * 80)
    print("STAGE 1: DATA PREPARATION")
    print("=" * 80)
    
    preparator = DatasetPreparator()
    datasets = []
    
    for config in dataset_configs:
        print(f"Processing dataset: {config['name']}")
        try:
            # Загружаем датасет
            df = pd.read_csv(config['filepath'])
            
            # Сэмплируем если нужно
            if config['sample_size'] and len(df) > config['sample_size']:
                print(f"  Sampling from {len(df)} to {config['sample_size']} rows...")
                df = df.sample(n=config['sample_size'], random_state=42)
            
            # Удаляем неинформативные колонки (id, имена и т.п.), если указаны
            if config.get('drop_columns'):
                drop_cols = [c for c in config['drop_columns'] if c in df.columns]
                if drop_cols:
                    df = df.drop(columns=drop_cols)
            
            # Разделяем на X и y
            X = df.drop(columns=[config['target_column']])
            y = df[config['target_column']]
            
            # Предобработка
            X_train, X_test, y_train, y_test, prep_info = preparator.preprocess_dataset(X, y)
            
            # Вычисляем imbalance ratio
            imbalance_ratio = preparator.calculate_imbalance_ratio(y_train)
            
            datasets.append({
                'name': config['name'],
                'X_train': X_train,
                'X_test': X_test,
                'y_train': y_train,
                'y_test': y_test,
                'dataset_size': len(X),
                'num_features': X_train.shape[1],
                'imbalance_ratio': imbalance_ratio
            })
            
            print(f"  ✓ Size: {len(X)}, Features: {X_train.shape[1]}, Imbalance: {imbalance_ratio:.3f}")
            
        except Exception as e:
            print(f"  ✗ Error processing {config['name']}: {e}")
            continue
    
    print()
    print(f"✓ Total datasets prepared: {len(datasets)}")
    print()
    
    # ========================================================================
    # STAGE 2: TRAINING BASE MODELS
    # ========================================================================
    print("=" * 80)
    print("STAGE 2: TRAINING BASE MODELS")
    print("=" * 80)
    print()
    
    trainer = BaseModelTrainer()
    all_results = trainer.train_all_models(datasets)
    
    print(f"✓ Total models trained: {len(all_results)}")
    print()
    
    # ========================================================================
    # STAGE 3: FEATURE ENGINEERING
    # ========================================================================
    print("=" * 80)
    print("STAGE 3: FEATURE ENGINEERING")
    print("=" * 80)
    print()
    
    engineer = MetaFeatureEngineer()
    meta_features_df = engineer.create_meta_features(all_results)
    
    # Сохраняем
    Path('results').mkdir(exist_ok=True)
    meta_features_df.to_csv('results/meta_features.csv', index=False)
    
    print(f"✓ Meta-features created: {len(meta_features_df)} samples, {len(meta_features_df.columns)} features")
    print(f"✓ Meta-features saved to results/meta_features.csv")
    print()
    
    # ========================================================================
    # STAGE 4: LABEL GENERATION
    # ========================================================================
    print("=" * 80)
    print("STAGE 4: LABEL GENERATION")
    print("=" * 80)
    print()
    
    labeler = RuleBasedLabeler()
    # generate_labels returns full df: features + label columns (no concat needed)
    labeled_data = labeler.generate_labels(meta_features_df)
    
    # Статистика
    labeler.print_label_statistics(labeled_data)
    
    labeled_data.to_csv('results/labeled_data.csv', index=False)
    
    print(f"✓ Labeled data saved to results/labeled_data.csv")
    print()
    
    # ========================================================================
    # STAGE 5: META-MODEL TRAINING
    # ========================================================================
    print("=" * 80)
    print("STAGE 5: META-MODEL TRAINING")
    print("=" * 80)
    
    meta_trainer = MetaModelTrainer()
    
    # Подготовка данных (уже включает train_test_split)
    # Исключаем строковые колонки (dataset_name, model_name, model_type)
    feature_cols = [col for col in meta_features_df.columns 
                   if col not in ['dataset_name', 'model_name', 'model_type']]
    label_cols = ['overfitting', 'underfitting', 'class_imbalance_issue', 'low_precision', 'low_recall']
    
    X_train, X_test, y_train, y_test = meta_trainer.prepare_data(
        labeled_data, feature_cols, label_cols
    )
    
    print(f"Train set: {len(X_train)} samples")
    print(f"Test set:  {len(X_test)} samples")
    print()
    
    # Обучение
    print("Training meta-model...")
    meta_trainer.train(X_train, y_train)
    print("✓ Meta-model trained successfully")
    print()
    
    # ========================================================================
    # STAGE 6: EVALUATION
    # ========================================================================
    print("=" * 80)
    print("STAGE 6: EVALUATION")
    print("=" * 80)
    print()
    
    print("Evaluating meta-model...")
    metrics = meta_trainer.evaluate(X_test, y_test)
    
    # Сохраняем модель и метрики
    meta_trainer.save_model('meta_model.pkl')
    
    with open('results/metrics.txt', 'w') as f:
        f.write("META-MODEL EVALUATION METRICS\n")
        f.write("=" * 50 + "\n\n")
        for label, metric in metrics.items():
            f.write(f"{label}:\n")
            f.write(f"  Accuracy: {metric['accuracy']:.3f}\n")
            if 'f1_score' in metric:
                f.write(f"  F1-score: {metric['f1_score']:.3f}\n")
            if 'macro_f1' in metric:
                f.write(f"  Macro F1: {metric['macro_f1']:.3f}\n")
            if 'micro_f1' in metric:
                f.write(f"  Micro F1: {metric['micro_f1']:.3f}\n")
            f.write("\n")
    
    print(f"✓ Model saved to models/meta_model.pkl")
    print(f"✓ Metrics saved to results/metrics.txt")
    print()
    
    # ========================================================================
    print("=" * 80)
    print("TRAINING COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print()
    print("Results saved to:")
    print("  - results/meta_features.csv")
    print("  - results/labeled_data.csv")
    print("  - results/metrics.txt")
    print("  - models/meta_model.pkl")
    print()
    print("=" * 80)


if __name__ == '__main__':
    main()
