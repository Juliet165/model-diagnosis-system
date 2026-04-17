"""
Модуль оценки и анализа мета-модели
Визуализация результатов, анализ важности признаков
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class MetaModelEvaluator:
    """Класс для оценки и анализа мета-модели"""
    
    def __init__(self, results_dir='results'):
        self.results_dir = Path(results_dir)
        self.results_dir.mkdir(parents=True, exist_ok=True)
        
        # Настройка стиля графиков
        plt.style.use('seaborn-v0_8-darkgrid')
        sns.set_palette("husl")
    
    def plot_feature_importance(self, importance_df, top_n=15):
        """
        Визуализация важности признаков
        
        Args:
            importance_df: DataFrame с важностью признаков
            top_n: количество топ признаков для отображения
        """
        # Средняя важность по всем классам
        importance_df['mean'] = importance_df.mean(axis=1)
        importance_df_sorted = importance_df.sort_values('mean', ascending=False)
        
        # Топ признаков
        top_features = importance_df_sorted.head(top_n)
        
        # График
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Убираем колонку mean для отображения
        plot_data = top_features.drop('mean', axis=1)
        
        plot_data.plot(kind='barh', ax=ax)
        ax.set_xlabel('Feature Importance')
        ax.set_ylabel('Features')
        ax.set_title(f'Top {top_n} Feature Importance by Problem Type')
        ax.legend(title='Problem Type', bbox_to_anchor=(1.05, 1), loc='upper left')
        
        plt.tight_layout()
        
        filepath = self.results_dir / 'feature_importance.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Feature importance plot saved to {filepath}")
        
        plt.close()
        
        return top_features
    
    def plot_confusion_matrices(self, y_test, y_pred, label_names):
        """
        Визуализация матриц ошибок для каждого класса
        
        Args:
            y_test: истинные метки
            y_pred: предсказанные метки
            label_names: названия классов
        """
        n_labels = len(label_names)
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, label_name in enumerate(label_names):
            y_true_i = y_test[:, i]
            y_pred_i = y_pred[:, i]
            
            cm = confusion_matrix(y_true_i, y_pred_i)
            
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i],
                       xticklabels=['No', 'Yes'], yticklabels=['No', 'Yes'])
            axes[i].set_title(f'{label_name}')
            axes[i].set_xlabel('Predicted')
            axes[i].set_ylabel('True')
        
        # Скрываем лишние подграфики
        for i in range(n_labels, len(axes)):
            axes[i].axis('off')
        
        plt.tight_layout()
        
        filepath = self.results_dir / 'confusion_matrices.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrices plot saved to {filepath}")
        
        plt.close()
    
    def plot_metrics_comparison(self, metrics):
        """
        Визуализация сравнения метрик по классам
        
        Args:
            metrics: словарь с метриками
        """
        # Подготовка данных
        labels = []
        accuracies = []
        f1_scores = []
        
        for label_name, label_metrics in metrics.items():
            if label_name != 'overall':
                labels.append(label_name)
                accuracies.append(label_metrics['accuracy'])
                f1_scores.append(label_metrics['f1_score'])
        
        # График
        x = np.arange(len(labels))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        bars1 = ax.bar(x - width/2, accuracies, width, label='Accuracy', alpha=0.8)
        bars2 = ax.bar(x + width/2, f1_scores, width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Problem Type')
        ax.set_ylabel('Score')
        ax.set_title('Meta-Model Performance by Problem Type')
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=45, ha='right')
        ax.legend()
        ax.set_ylim([0, 1.1])
        
        # Добавляем значения на столбцы
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.2f}',
                       ha='center', va='bottom', fontsize=9)
        
        plt.tight_layout()
        
        filepath = self.results_dir / 'metrics_comparison.png'
        plt.savefig(filepath, dpi=300, bbox_inches='tight')
        print(f"✓ Metrics comparison plot saved to {filepath}")
        
        plt.close()
    
    def generate_report(self, metrics, importance_df, y_test, y_pred, label_names):
        """
        Генерация текстового отчёта
        
        Args:
            metrics: словарь с метриками
            importance_df: DataFrame с важностью признаков
            y_test: истинные метки
            y_pred: предсказанные метки
            label_names: названия классов
        """
        report_lines = []
        
        report_lines.append("="*80)
        report_lines.append("META-MODEL EVALUATION REPORT")
        report_lines.append("="*80)
        report_lines.append("")
        
        # Общие метрики
        report_lines.append("OVERALL METRICS")
        report_lines.append("-"*80)
        overall = metrics['overall']
        report_lines.append(f"Overall Accuracy: {overall['accuracy']:.4f}")
        report_lines.append(f"Macro F1-Score:   {overall['macro_f1']:.4f}")
        report_lines.append(f"Micro F1-Score:   {overall['micro_f1']:.4f}")
        report_lines.append("")
        
        # Метрики по классам
        report_lines.append("METRICS BY PROBLEM TYPE")
        report_lines.append("-"*80)
        report_lines.append(f"{'Problem Type':<30} {'Accuracy':>10} {'F1-Score':>10}")
        report_lines.append("-"*80)
        
        for label_name, label_metrics in metrics.items():
            if label_name != 'overall':
                report_lines.append(
                    f"{label_name:<30} {label_metrics['accuracy']:>10.4f} "
                    f"{label_metrics['f1_score']:>10.4f}"
                )
        
        report_lines.append("")
        
        # Топ важных признаков
        report_lines.append("TOP 10 MOST IMPORTANT FEATURES")
        report_lines.append("-"*80)
        
        importance_df['mean'] = importance_df.mean(axis=1)
        top_features = importance_df.nlargest(10, 'mean')
        
        for i, (feat_name, row) in enumerate(top_features.iterrows(), 1):
            report_lines.append(f"{i:2d}. {feat_name:<30} (mean importance: {row['mean']:.4f})")
        
        report_lines.append("")
        
        # Детальный classification report для каждого класса
        report_lines.append("DETAILED CLASSIFICATION REPORTS")
        report_lines.append("-"*80)
        
        for i, label_name in enumerate(label_names):
            report_lines.append(f"\n{label_name}:")
            report_lines.append("-"*40)
            
            y_true_i = y_test[:, i]
            y_pred_i = y_pred[:, i]
            
            report = classification_report(y_true_i, y_pred_i, 
                                          target_names=['No', 'Yes'],
                                          zero_division=0)
            report_lines.append(report)
        
        report_lines.append("="*80)
        
        # Сохранение отчёта
        report_text = "\n".join(report_lines)
        
        filepath = self.results_dir / 'evaluation_report.txt'
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"✓ Evaluation report saved to {filepath}")
        
        # Также выводим в консоль
        print("\n" + report_text)
        
        return report_text
    
    def analyze_predictions(self, X_test, y_test, y_pred, label_names, feature_names):
        """
        Анализ предсказаний: где модель ошибается
        
        Args:
            X_test: признаки тестовой выборки
            y_test: истинные метки
            y_pred: предсказанные метки
            label_names: названия классов
            feature_names: названия признаков
        """
        print("\n" + "="*80)
        print("PREDICTION ANALYSIS")
        print("="*80)
        
        for i, label_name in enumerate(label_names):
            y_true_i = y_test[:, i]
            y_pred_i = y_pred[:, i]
            
            # Находим ошибки
            errors = y_true_i != y_pred_i
            n_errors = errors.sum()
            
            if n_errors == 0:
                print(f"\n{label_name}: No errors!")
                continue
            
            print(f"\n{label_name}: {n_errors} errors")
            
            # False Positives
            fp = (y_true_i == 0) & (y_pred_i == 1)
            n_fp = fp.sum()
            
            # False Negatives
            fn = (y_true_i == 1) & (y_pred_i == 0)
            n_fn = fn.sum()
            
            print(f"  False Positives: {n_fp}")
            print(f"  False Negatives: {n_fn}")
        
        print("="*80 + "\n")


if __name__ == '__main__':
    print("This module should be run through main.py")
    print("Example usage:")
    print("  evaluator = MetaModelEvaluator()")
    print("  evaluator.plot_feature_importance(importance_df)")
    print("  evaluator.generate_report(metrics, importance_df, y_test, y_pred, label_names)")
