"""
Модуль генерации разметки (rule-based)
Автоматическая разметка проблем моделей на основе правил
"""

import pandas as pd
import numpy as np


class RuleBasedLabeler:
    """Класс для автоматической разметки проблем моделей"""
    
    def __init__(self, 
                 overfitting_threshold=0.1,
                 underfitting_threshold=0.6,
                 low_recall_threshold=0.6,
                 low_precision_threshold=0.6,
                 imbalance_recall_threshold=0.6):
        """
        Args:
            overfitting_threshold: порог разницы train-test для переобучения
            underfitting_threshold: порог train_score для недообучения
            low_recall_threshold: порог для низкого recall
            low_precision_threshold: порог для низкого precision
            imbalance_recall_threshold: порог recall для проблем с дисбалансом
        """
        self.overfitting_threshold = overfitting_threshold
        self.underfitting_threshold = underfitting_threshold
        self.low_recall_threshold = low_recall_threshold
        self.low_precision_threshold = low_precision_threshold
        self.imbalance_recall_threshold = imbalance_recall_threshold
    
    def generate_labels(self, meta_features_df):
        """
        Генерация разметки для всех моделей
        
        Args:
            meta_features_df: DataFrame с мета-признаками
            
        Returns:
            DataFrame с добавленными метками проблем
        """
        df = meta_features_df.copy()
        
        # Генерация меток
        df['overfitting'] = df.apply(self._detect_overfitting, axis=1)
        df['underfitting'] = df.apply(self._detect_underfitting, axis=1)
        df['class_imbalance_issue'] = df.apply(self._detect_imbalance_issue, axis=1)
        df['low_precision'] = df.apply(self._detect_low_precision, axis=1)
        df['low_recall'] = df.apply(self._detect_low_recall, axis=1)
        
        return df
    
    def _detect_overfitting(self, row):
        """
        Определение переобучения
        
        Правило: train_score - test_score > threshold
        """
        gap = row['train_score'] - row['test_score']
        return 1 if gap > self.overfitting_threshold else 0
    
    def _detect_underfitting(self, row):
        """
        Определение недообучения
        
        Правило: train_score < threshold
        """
        return 1 if row['train_score'] < self.underfitting_threshold else 0
    
    def _detect_imbalance_issue(self, row):
        """
        Определение проблем с дисбалансом классов
        
        Правило: recall < threshold (модель плохо находит миноритарный класс)
        """
        return 1 if row['recall'] < self.imbalance_recall_threshold else 0
    
    def _detect_low_precision(self, row):
        """
        Определение низкой точности
        
        Правило: precision < threshold
        """
        return 1 if row['precision'] < self.low_precision_threshold else 0
    
    def _detect_low_recall(self, row):
        """
        Определение низкой полноты
        
        Правило: recall < threshold
        """
        return 1 if row['recall'] < self.low_recall_threshold else 0
    
    def get_label_columns(self):
        """
        Получить список колонок с метками
        
        Returns:
            список имён колонок
        """
        return [
            'overfitting',
            'underfitting',
            'class_imbalance_issue',
            'low_precision',
            'low_recall'
        ]
    
    def print_label_statistics(self, labeled_df):
        """
        Вывод статистики по меткам
        
        Args:
            labeled_df: DataFrame с метками
        """
        label_cols = self.get_label_columns()
        
        print("\n" + "="*60)
        print("LABEL STATISTICS")
        print("="*60)
        
        total = len(labeled_df)
        
        for label in label_cols:
            count = labeled_df[label].sum()
            percentage = (count / total) * 100
            print(f"{label:25s}: {count:4d} / {total:4d} ({percentage:5.1f}%)")
        
        # Статистика по комбинациям
        print("\n" + "-"*60)
        print("Models with multiple issues:")
        
        labeled_df['num_issues'] = labeled_df[label_cols].sum(axis=1)
        
        for n in range(6):
            count = (labeled_df['num_issues'] == n).sum()
            percentage = (count / total) * 100
            print(f"  {n} issues: {count:4d} ({percentage:5.1f}%)")
        
        print("="*60 + "\n")


if __name__ == '__main__':
    print("This module should be run through main.py")
    print("Example usage:")
    print("  labeler = RuleBasedLabeler()")
    print("  labeled_data = labeler.generate_labels(meta_features_df)")
