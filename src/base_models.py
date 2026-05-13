"""
Модуль обучения базовых моделей
Обучение различных моделей с разными параметрами для создания разнообразия
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, 
    roc_auc_score, confusion_matrix
)
import lightgbm as lgb
import warnings
warnings.filterwarnings('ignore')


class BaseModelTrainer:
    """Класс для обучения базовых моделей с различными параметрами"""
    
    def __init__(self):
        self.model_configs = self._get_model_configs()
    
    def _get_model_configs(self):
        """
        Конфигурации моделей с различными параметрами
        Создаём слабые, нормальные и переобученные модели
        """
        configs = []
        
        # Logistic Regression - расширенный набор
        configs.extend([
            {
                'name': 'LogisticRegression_very_weak',
                'model': LogisticRegression(C=0.001, max_iter=20, random_state=42),
                'type': 'underfitting'
            },
            {
                'name': 'LogisticRegression_weak',
                'model': LogisticRegression(C=0.01, max_iter=50, random_state=42),
                'type': 'underfitting'
            },
            {
                'name': 'LogisticRegression_weak_v2',
                'model': LogisticRegression(C=0.05, max_iter=100, random_state=123),
                'type': 'underfitting'
            },
            {
                'name': 'LogisticRegression_normal',
                'model': LogisticRegression(C=1.0, max_iter=1000, random_state=42),
                'type': 'normal'
            },
            {
                'name': 'LogisticRegression_normal_v2',
                'model': LogisticRegression(C=1.0, max_iter=1000, random_state=123),
                'type': 'normal'
            },
            {
                'name': 'LogisticRegression_overfit',
                'model': LogisticRegression(C=100, max_iter=1000, random_state=42),
                'type': 'overfitting'
            },
            {
                'name': 'LogisticRegression_very_overfit',
                'model': LogisticRegression(C=1000, max_iter=1000, random_state=42),
                'type': 'overfitting'
            }
        ])
        
        # Random Forest - расширенный набор
        configs.extend([
            {
                'name': 'RandomForest_very_weak',
                'model': RandomForestClassifier(n_estimators=5, max_depth=1, random_state=42),
                'type': 'underfitting'
            },
            {
                'name': 'RandomForest_weak',
                'model': RandomForestClassifier(n_estimators=10, max_depth=2, random_state=42),
                'type': 'underfitting'
            },
            {
                'name': 'RandomForest_weak_v2',
                'model': RandomForestClassifier(n_estimators=20, max_depth=3, random_state=123),
                'type': 'underfitting'
            },
            {
                'name': 'RandomForest_normal',
                'model': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42),
                'type': 'normal'
            },
            {
                'name': 'RandomForest_normal_v2',
                'model': RandomForestClassifier(n_estimators=100, max_depth=8, random_state=123),
                'type': 'normal'
            },
            {
                'name': 'RandomForest_normal_v3',
                'model': RandomForestClassifier(n_estimators=150, max_depth=12, random_state=456),
                'type': 'normal'
            },
            {
                'name': 'RandomForest_overfit',
                'model': RandomForestClassifier(n_estimators=200, max_depth=None, 
                                                min_samples_split=2, random_state=42),
                'type': 'overfitting'
            },
            {
                'name': 'RandomForest_very_overfit',
                'model': RandomForestClassifier(n_estimators=300, max_depth=None, 
                                                min_samples_split=2, min_samples_leaf=1, random_state=42),
                'type': 'overfitting'
            }
        ])
        
        # Gradient Boosting - расширенный набор
        configs.extend([
            {
                'name': 'GradientBoosting_very_weak',
                'model': GradientBoostingClassifier(n_estimators=5, max_depth=1, 
                                                    learning_rate=0.005, random_state=42),
                'type': 'underfitting'
            },
            {
                'name': 'GradientBoosting_weak',
                'model': GradientBoostingClassifier(n_estimators=10, max_depth=1, 
                                                    learning_rate=0.01, random_state=42),
                'type': 'underfitting'
            },
            {
                'name': 'GradientBoosting_weak_v2',
                'model': GradientBoostingClassifier(n_estimators=20, max_depth=2, 
                                                    learning_rate=0.05, random_state=123),
                'type': 'underfitting'
            },
            {
                'name': 'GradientBoosting_normal',
                'model': GradientBoostingClassifier(n_estimators=100, max_depth=3, 
                                                    learning_rate=0.1, random_state=42),
                'type': 'normal'
            },
            {
                'name': 'GradientBoosting_normal_v2',
                'model': GradientBoostingClassifier(n_estimators=100, max_depth=4, 
                                                    learning_rate=0.1, random_state=123),
                'type': 'normal'
            },
            {
                'name': 'GradientBoosting_overfit',
                'model': GradientBoostingClassifier(n_estimators=200, max_depth=10, 
                                                    learning_rate=0.3, random_state=42),
                'type': 'overfitting'
            },
            {
                'name': 'GradientBoosting_very_overfit',
                'model': GradientBoostingClassifier(n_estimators=300, max_depth=15, 
                                                    learning_rate=0.5, random_state=42),
                'type': 'overfitting'
            }
        ])
        
        # LightGBM - расширенный набор
        configs.extend([
            {
                'name': 'LightGBM_very_weak',
                'model': lgb.LGBMClassifier(n_estimators=5, max_depth=1, 
                                           learning_rate=0.005, random_state=42, verbose=-1),
                'type': 'underfitting'
            },
            {
                'name': 'LightGBM_weak',
                'model': lgb.LGBMClassifier(n_estimators=10, max_depth=2, 
                                           learning_rate=0.01, random_state=42, verbose=-1),
                'type': 'underfitting'
            },
            {
                'name': 'LightGBM_weak_v2',
                'model': lgb.LGBMClassifier(n_estimators=20, max_depth=2, 
                                           learning_rate=0.05, random_state=123, verbose=-1),
                'type': 'underfitting'
            },
            {
                'name': 'LightGBM_normal',
                'model': lgb.LGBMClassifier(n_estimators=100, max_depth=5, 
                                           learning_rate=0.1, random_state=42, verbose=-1),
                'type': 'normal'
            },
            {
                'name': 'LightGBM_normal_v2',
                'model': lgb.LGBMClassifier(n_estimators=100, max_depth=6, 
                                           learning_rate=0.1, random_state=123, verbose=-1),
                'type': 'normal'
            },
            {
                'name': 'LightGBM_normal_v3',
                'model': lgb.LGBMClassifier(n_estimators=150, max_depth=5, 
                                           learning_rate=0.05, random_state=456, verbose=-1),
                'type': 'normal'
            },
            {
                'name': 'LightGBM_overfit',
                'model': lgb.LGBMClassifier(n_estimators=200, max_depth=15, 
                                           learning_rate=0.3, random_state=42, verbose=-1),
                'type': 'overfitting'
            },
            {
                'name': 'LightGBM_very_overfit',
                'model': lgb.LGBMClassifier(n_estimators=300, max_depth=20, 
                                           learning_rate=0.5, random_state=42, verbose=-1),
                'type': 'overfitting'
            }
        ])
        
        return configs
    
    def train_model(self, model, X_train, y_train, X_test, y_test):
        """
        Обучение модели и вычисление метрик
        
        Args:
            model: модель sklearn
            X_train, y_train: обучающая выборка
            X_test, y_test: тестовая выборка
            
        Returns:
            словарь с метриками и матрицей ошибок
        """
        # Обучение
        model.fit(X_train, y_train)
        
        # Предсказания
        y_train_pred = model.predict(X_train)
        y_test_pred = model.predict(X_test)
        
        # Вероятности (для ROC-AUC)
        try:
            y_test_proba = model.predict_proba(X_test)[:, 1]
        except:
            y_test_proba = y_test_pred
        
        # Метрики на train
        train_accuracy = accuracy_score(y_train, y_train_pred)
        
        # Метрики на test
        test_accuracy = accuracy_score(y_test, y_test_pred)
        precision = precision_score(y_test, y_test_pred, zero_division=0)
        recall = recall_score(y_test, y_test_pred, zero_division=0)
        f1 = f1_score(y_test, y_test_pred, zero_division=0)
        
        try:
            roc_auc = roc_auc_score(y_test, y_test_proba)
        except:
            roc_auc = 0.5
        
        # Матрица ошибок
        cm = confusion_matrix(y_test, y_test_pred)
        tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
        
        return {
            'train_score': train_accuracy,
            'test_score': test_accuracy,
            'accuracy': test_accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'roc_auc': roc_auc,
            'tp': int(tp),
            'tn': int(tn),
            'fp': int(fp),
            'fn': int(fn)
        }
    
    def calculate_baseline_metrics(self, y_train, y_test):
        """
        Вычисление baseline метрик
        
        Args:
            y_train: целевая переменная обучающей выборки
            y_test: целевая переменная тестовой выборки
            
        Returns:
            словарь с baseline метриками
        """
        # Majority baseline
        majority_class = np.bincount(y_train).argmax()
        y_pred_majority = np.full_like(y_test, majority_class)
        
        baseline_accuracy = accuracy_score(y_test, y_pred_majority)
        baseline_f1 = f1_score(y_test, y_pred_majority, zero_division=0)
        
        # Random baseline
        y_pred_random = np.random.choice([0, 1], size=len(y_test), 
                                        p=[np.mean(y_train == 0), np.mean(y_train == 1)])
        random_accuracy = accuracy_score(y_test, y_pred_random)
        random_f1 = f1_score(y_test, y_pred_random, zero_division=0)
        
        return {
            'baseline_accuracy': baseline_accuracy,
            'baseline_f1': baseline_f1,
            'random_accuracy': random_accuracy,
            'random_f1': random_f1
        }
    
    def train_all_models(self, prepared_datasets):
        """
        Обучение всех моделей на всех датасетах
        
        Args:
            prepared_datasets: список подготовленных датасетов
            
        Returns:
            список результатов обучения
        """
        results = []
        
        for dataset in prepared_datasets:
            print(f"\nTraining models on dataset: {dataset['name']}")
            
            # Преобразуем в numpy: убирает проблемы с feature names mismatch
            # (X_train/X_test после OHE могут иметь разные имена/spec-символы),
            # а LightGBM не поддерживает спецсимволы (;, $, [, ( и т.п.) в именах.
            import numpy as _np
            X_train = _np.asarray(dataset['X_train'])
            X_test = _np.asarray(dataset['X_test'])
            y_train = _np.asarray(dataset['y_train'])
            y_test = _np.asarray(dataset['y_test'])
            
            # Если число колонок различается — выравниваем по min (защита)
            if X_train.shape[1] != X_test.shape[1]:
                k = min(X_train.shape[1], X_test.shape[1])
                X_train = X_train[:, :k]
                X_test = X_test[:, :k]
            
            # Baseline метрики
            baseline_metrics = self.calculate_baseline_metrics(y_train, y_test)
            
            # Обучение моделей
            for config in self.model_configs:
                try:
                    print(f"  Training: {config['name']}")
                    
                    metrics = self.train_model(
                        config['model'], 
                        X_train, y_train, 
                        X_test, y_test
                    )
                    
                    # Собираем результат
                    result = {
                        'dataset_name': dataset['name'],
                        'model_name': config['name'],
                        'model_type': config['type'],
                        'dataset_size': dataset['dataset_size'],
                        'num_features': dataset['num_features'],
                        'imbalance_ratio': dataset['imbalance_ratio'],
                        **metrics,
                        **baseline_metrics
                    }
                    
                    results.append(result)
                    
                    print(f"    ✓ Accuracy: {metrics['accuracy']:.3f}, "
                          f"F1: {metrics['f1_score']:.3f}, "
                          f"Train-Test gap: {metrics['train_score'] - metrics['test_score']:.3f}")
                    
                except Exception as e:
                    print(f"    ✗ Error training {config['name']}: {str(e)}")
                    continue
        
        print(f"\n✓ Total models trained: {len(results)}")
        return results


if __name__ == '__main__':
    print("This module should be run through main.py")
    print("Example usage:")
    print("  trainer = BaseModelTrainer()")
    print("  results = trainer.train_all_models(prepared_datasets)")
