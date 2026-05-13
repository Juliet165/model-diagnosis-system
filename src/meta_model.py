"""
Модуль обучения мета-модели
Multi-label классификация для диагностики проблем моделей
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import f1_score, accuracy_score, classification_report
import lightgbm as lgb
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class MetaModelTrainer:
    """Класс для обучения мета-модели"""
    
    def __init__(self, model_dir='models'):
        self.model_dir = Path(model_dir)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.model = None
        self.feature_names = None
        self.label_names = None
    
    def prepare_data(self, labeled_df, feature_cols, label_cols, test_size=0.2, random_state=42):
        """
        Подготовка данных для обучения
        
        Args:
            labeled_df: DataFrame с признаками и метками
            feature_cols: список колонок с признаками
            label_cols: список колонок с метками
            test_size: размер тестовой выборки
            random_state: random seed
            
        Returns:
            X_train, X_test, y_train, y_test
        """
        X = labeled_df[feature_cols].values
        y = labeled_df[label_cols].values
        
        self.feature_names = feature_cols
        self.label_names = label_cols
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        
        return X_train, X_test, y_train, y_test
    
    def train(self, X_train, y_train):
        """
        Обучение мета-модели
        
        Args:
            X_train: признаки обучающей выборки
            y_train: метки обучающей выборки
        """
        print("\nTraining meta-model...")
        
        # Базовая модель LightGBM
        base_model = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42,
            verbose=-1
        )
        
        # MultiOutput для multi-label классификации
        self.model = MultiOutputClassifier(base_model)
        
        # Обучение
        self.model.fit(X_train, y_train)
        
        print("✓ Meta-model trained successfully")
    
    def predict(self, X):
        """
        Предсказание проблем для новых моделей
        
        Args:
            X: признаки
            
        Returns:
            предсказанные метки
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """
        Предсказание вероятностей наличия проблем
        
        Args:
            X: признаки (n_samples, n_features)
            
        Returns:
            np.ndarray (n_samples, n_labels) — вероятность класса 1 для каждой метки
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # MultiOutputClassifier.predict_proba возвращает список из n_labels массивов (n_samples, 2)
        proba_list = self.model.predict_proba(X)
        # Берём вероятность положительного класса для каждой метки
        proba = np.column_stack([p[:, 1] for p in proba_list])
        return proba
    
    def evaluate(self, X_test, y_test):
        """
        Оценка качества мета-модели
        
        Args:
            X_test: признаки тестовой выборки
            y_test: метки тестовой выборки
            
        Returns:
            словарь с метриками
        """
        print("\nEvaluating meta-model...")
        
        y_pred = self.predict(X_test)
        
        # Метрики для каждого класса
        metrics = {}
        
        for i, label_name in enumerate(self.label_names):
            y_true_i = y_test[:, i]
            y_pred_i = y_pred[:, i]
            
            acc = accuracy_score(y_true_i, y_pred_i)
            f1 = f1_score(y_true_i, y_pred_i, zero_division=0)
            
            metrics[label_name] = {
                'accuracy': acc,
                'f1_score': f1
            }
            
            print(f"  {label_name:25s}: Accuracy={acc:.3f}, F1={f1:.3f}")
        
        # Общие метрики
        overall_acc = accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)
        micro_f1 = f1_score(y_test, y_pred, average='micro', zero_division=0)
        
        metrics['overall'] = {
            'accuracy': overall_acc,
            'macro_f1': macro_f1,
            'micro_f1': micro_f1
        }
        
        print(f"\n  Overall Accuracy: {overall_acc:.3f}")
        print(f"  Macro F1: {macro_f1:.3f}")
        print(f"  Micro F1: {micro_f1:.3f}")
        
        return metrics
    
    def get_feature_importance(self):
        """
        Получение важности признаков
        
        Returns:
            DataFrame с важностью признаков для каждого класса
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        importance_dict = {}
        
        for i, (estimator, label_name) in enumerate(zip(self.model.estimators_, self.label_names)):
            if hasattr(estimator, 'feature_importances_'):
                importance_dict[label_name] = estimator.feature_importances_
        
        importance_df = pd.DataFrame(importance_dict, index=self.feature_names)
        
        return importance_df
    
    def save_model(self, filename='meta_model.pkl'):
        """
        Сохранение модели
        
        Args:
            filename: имя файла
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        filepath = self.model_dir / filename
        
        model_data = {
            'model': self.model,
            'feature_names': self.feature_names,
            'label_names': self.label_names
        }
        
        joblib.dump(model_data, filepath)
        print(f"\n✓ Model saved to {filepath}")
    
    def load_model(self, filename='meta_model.pkl'):
        """
        Загрузка модели
        
        Args:
            filename: имя файла
        """
        filepath = self.model_dir / filename
        
        if not filepath.exists():
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        model_data = joblib.load(filepath)
        
        self.model = model_data['model']
        self.feature_names = model_data['feature_names']
        self.label_names = model_data['label_names']
        
        print(f"✓ Model loaded from {filepath}")
    
    def diagnose_model(self, features_dict):
        """
        Диагностика одной модели
        
        Args:
            features_dict: словарь с признаками модели
            
        Returns:
            словарь с диагнозом
        """
        if self.model is None:
            raise ValueError("Model not trained yet")
        
        # Формируем вектор признаков
        X = np.array([[features_dict[feat] for feat in self.feature_names]])
        
        # Предсказание
        y_pred = self.predict(X)[0]
        
        # Формируем результат
        diagnosis = {
            label: bool(pred) for label, pred in zip(self.label_names, y_pred)
        }
        
        # Добавляем общую оценку
        num_issues = sum(y_pred)
        
        if num_issues == 0:
            diagnosis['status'] = 'GOOD'
            diagnosis['message'] = 'Модель готова к использованию'
        elif num_issues <= 2:
            diagnosis['status'] = 'WARNING'
            diagnosis['message'] = 'Модель имеет незначительные проблемы'
        else:
            diagnosis['status'] = 'CRITICAL'
            diagnosis['message'] = 'Модель имеет серьёзные проблемы'
        
        diagnosis['num_issues'] = int(num_issues)
        
        return diagnosis


if __name__ == '__main__':
    print("This module should be run through main.py")
    print("Example usage:")
    print("  trainer = MetaModelTrainer()")
    print("  X_train, X_test, y_train, y_test = trainer.prepare_data(...)")
    print("  trainer.train(X_train, y_train)")
    print("  metrics = trainer.evaluate(X_test, y_test)")
