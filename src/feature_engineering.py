"""
Модуль формирования мета-признаков
Преобразование метрик моделей в признаки для мета-обучения
"""

import pandas as pd
import numpy as np


class MetaFeatureEngineer:
    """Класс для формирования мета-признаков"""
    
    def __init__(self):
        pass
    
    def create_meta_features(self, model_results):
        """
        Создание мета-признаков из результатов обучения моделей
        
        Args:
            model_results: список результатов обучения моделей
            
        Returns:
            DataFrame с мета-признаками
        """
        meta_features_list = []
        
        for result in model_results:
            features = self._extract_features(result)
            meta_features_list.append(features)
        
        df = pd.DataFrame(meta_features_list)
        return df
    
    def _extract_features(self, result):
        """
        Извлечение признаков из одного результата
        
        Args:
            result: словарь с метриками модели
            
        Returns:
            словарь с мета-признаками
        """
        features = {}
        
        # 1. Базовые метрики
        features['accuracy'] = result['accuracy']
        features['precision'] = result['precision']
        features['recall'] = result['recall']
        features['f1_score'] = result['f1_score']
        features['roc_auc'] = result['roc_auc']
        
        # 2. Метрики train/test
        features['train_score'] = result['train_score']
        features['test_score'] = result['test_score']
        features['train_test_gap'] = result['train_score'] - result['test_score']
        
        # 3. Нормализованные метрики (относительно baseline)
        baseline_f1 = result['baseline_f1'] if result['baseline_f1'] > 0 else 0.01
        baseline_acc = result['baseline_accuracy'] if result['baseline_accuracy'] > 0 else 0.01
        
        features['f1_vs_baseline'] = result['f1_score'] / baseline_f1
        features['accuracy_vs_baseline'] = result['accuracy'] / baseline_acc
        
        # 4. Ошибки (False Positive Rate, False Negative Rate)
        tp = result['tp']
        tn = result['tn']
        fp = result['fp']
        fn = result['fn']
        
        features['fp_rate'] = fp / (fp + tn) if (fp + tn) > 0 else 0
        features['fn_rate'] = fn / (fn + tp) if (fn + tp) > 0 else 0
        
        # 5. Матрица ошибок (абсолютные значения)
        features['tp'] = tp
        features['tn'] = tn
        features['fp'] = fp
        features['fn'] = fn
        
        # 6. Дополнительные метрики
        # Specificity (True Negative Rate)
        features['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
        
        # Balanced accuracy
        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
        features['balanced_accuracy'] = (sensitivity + features['specificity']) / 2
        
        # 7. Характеристики датасета
        features['dataset_size'] = result['dataset_size']
        features['num_features'] = result['num_features']
        features['imbalance_ratio'] = result['imbalance_ratio']
        
        # 8. Дополнительные производные признаки
        # Разница precision-recall (индикатор дисбаланса)
        features['precision_recall_gap'] = abs(result['precision'] - result['recall'])
        
        # Отношение ошибок
        features['fp_fn_ratio'] = fp / fn if fn > 0 else (fp if fp > 0 else 1)
        
        # Метаданные (для анализа, не используются в обучении)
        features['dataset_name'] = result['dataset_name']
        features['model_name'] = result['model_name']
        features['model_type'] = result['model_type']
        
        return features
    
    def get_feature_names(self):
        """
        Получить список имён признаков для обучения
        (исключая метаданные)
        
        Returns:
            список имён признаков
        """
        return [
            'accuracy', 'precision', 'recall', 'f1_score', 'roc_auc',
            'train_score', 'test_score', 'train_test_gap',
            'f1_vs_baseline', 'accuracy_vs_baseline',
            'fp_rate', 'fn_rate',
            'tp', 'tn', 'fp', 'fn',
            'specificity', 'balanced_accuracy',
            'dataset_size', 'num_features', 'imbalance_ratio',
            'precision_recall_gap', 'fp_fn_ratio'
        ]
    
    def get_metadata_columns(self):
        """
        Получить список колонок с метаданными
        
        Returns:
            список имён колонок
        """
        return ['dataset_name', 'model_name', 'model_type']


if __name__ == '__main__':
    print("This module should be run through main.py")
    print("Example usage:")
    print("  engineer = MetaFeatureEngineer()")
    print("  meta_features = engineer.create_meta_features(model_results)")
