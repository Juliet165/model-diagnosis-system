"""
Модуль подготовки данных
Загрузка, очистка и предобработка датасетов
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')


class DatasetPreparator:
    """Класс для подготовки датасетов"""
    
    def __init__(self, data_dir='data/raw', output_dir='data/processed'):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
    def load_dataset(self, filepath, target_column):
        """
        Загрузка датасета
        
        Args:
            filepath: путь к файлу
            target_column: название целевой колонки
            
        Returns:
            X, y, dataset_info
        """
        df = pd.read_csv(filepath)
        
        # Отделяем целевую переменную
        if target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in dataset")
        
        y = df[target_column]
        X = df.drop(columns=[target_column])
        
        # Информация о датасете
        dataset_info = {
            'name': Path(filepath).stem,
            'size': len(df),
            'num_features': len(X.columns),
            'num_classes': len(y.unique()),
            'class_distribution': y.value_counts().to_dict()
        }
        
        return X, y, dataset_info
    
    def preprocess_dataset(self, X, y, test_size=0.3, random_state=42):
        """
        Предобработка датасета
        
        Args:
            X: признаки
            y: целевая переменная
            test_size: размер тестовой выборки
            random_state: random seed
            
        Returns:
            X_train, X_test, y_train, y_test, preprocessor_info
        """
        # Кодируем целевую переменную (если строковая или категориальная)
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        
        # Бинаризация целевой переменной (если не бинарная)
        unique_classes = np.unique(y_encoded)
        if len(unique_classes) > 2:
            # Преобразуем в бинарную задачу (например, по медиане)
            median_val = np.median(y_encoded)
            y_encoded = (y_encoded > median_val).astype(int)
        
        # Разделение на train/test
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        # Обработка признаков
        X_train_processed = self._process_features(X_train)
        X_test_processed = self._process_features(X_test)
        
        # Информация о предобработке
        preprocessor_info = {
            'num_features_after': X_train_processed.shape[1],
            'train_size': len(X_train_processed),
            'test_size': len(X_test_processed),
            'class_balance': {
                'train': np.bincount(y_train).tolist(),
                'test': np.bincount(y_test).tolist()
            }
        }
        
        return X_train_processed, X_test_processed, y_train, y_test, preprocessor_info
    
    def _process_features(self, X):
        """
        Обработка признаков: заполнение пропусков, кодирование категориальных
        
        Args:
            X: DataFrame с признаками
            
        Returns:
            обработанный DataFrame
        """
        X = X.copy()
        
        # Разделяем на числовые и категориальные
        numeric_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
        categorical_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        
        # Обработка числовых признаков
        if len(numeric_cols) > 0:
            imputer_num = SimpleImputer(strategy='median')
            X_numeric_imputed = imputer_num.fit_transform(X[numeric_cols])
            X_numeric_df = pd.DataFrame(X_numeric_imputed, columns=numeric_cols, index=X.index)
            X[numeric_cols] = X_numeric_df
        
        # Обработка категориальных признаков
        if len(categorical_cols) > 0:
            # Заполняем пропуски
            imputer_cat = SimpleImputer(strategy='most_frequent')
            X_cat_imputed = imputer_cat.fit_transform(X[categorical_cols])
            X_cat_df = pd.DataFrame(X_cat_imputed, columns=categorical_cols, index=X.index)
            X[categorical_cols] = X_cat_df
            
            # One-Hot Encoding
            X = pd.get_dummies(X, columns=categorical_cols, drop_first=True)
        
        return X
    
    def calculate_imbalance_ratio(self, y):
        """
        Вычисление коэффициента дисбаланса классов
        
        Args:
            y: целевая переменная
            
        Returns:
            imbalance_ratio (доля меньшего класса)
        """
        counts = np.bincount(y)
        return min(counts) / sum(counts)
    
    def prepare_all_datasets(self, dataset_configs):
        """
        Подготовка всех датасетов
        
        Args:
            dataset_configs: список конфигураций датасетов
                [{'filepath': '...', 'target_column': '...', 'name': '...'}, ...]
                
        Returns:
            список подготовленных датасетов
        """
        prepared_datasets = []
        
        for config in dataset_configs:
            print(f"Processing dataset: {config['name']}")
            
            try:
                # Загрузка
                X, y, dataset_info = self.load_dataset(
                    config['filepath'], 
                    config['target_column']
                )
                
                # Предобработка
                X_train, X_test, y_train, y_test, prep_info = self.preprocess_dataset(X, y)
                
                # Дополнительная информация
                imbalance_ratio = self.calculate_imbalance_ratio(y_train)
                
                prepared_data = {
                    'name': config['name'],
                    'X_train': X_train,
                    'X_test': X_test,
                    'y_train': y_train,
                    'y_test': y_test,
                    'dataset_size': dataset_info['size'],
                    'num_features': X_train.shape[1],
                    'imbalance_ratio': imbalance_ratio,
                    'info': {**dataset_info, **prep_info}
                }
                
                prepared_datasets.append(prepared_data)
                
                print(f"  ✓ Size: {dataset_info['size']}, Features: {X_train.shape[1]}, "
                      f"Imbalance: {imbalance_ratio:.3f}")
                
            except Exception as e:
                print(f"  ✗ Error processing {config['name']}: {str(e)}")
                continue
        
        return prepared_datasets


def load_sklearn_breast_cancer():
    """Загрузка датасета Breast Cancer из sklearn"""
    from sklearn.datasets import load_breast_cancer
    
    data = load_breast_cancer()
    X = pd.DataFrame(data.data, columns=data.feature_names)
    y = pd.Series(data.target, name='target')
    
    return X, y


if __name__ == '__main__':
    # Пример использования
    preparator = DatasetPreparator()
    
    # Пример конфигурации для sklearn датасета
    X, y = load_sklearn_breast_cancer()
    
    # Сохраняем как CSV для единообразия
    df = pd.concat([X, y], axis=1)
    output_path = Path('data/raw/breast_cancer.csv')
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    
    print("Example dataset saved to data/raw/breast_cancer.csv")
    print("Place your datasets in data/raw/ and configure them in main.py")
