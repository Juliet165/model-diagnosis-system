"""
Скрипт для диагностики качества модели с использованием обученной мета-модели
"""

import numpy as np
import argparse
from pathlib import Path
from src.meta_model import MetaModelTrainer


def diagnose_from_metrics(
    accuracy, precision, recall, f1_score, roc_auc,
    train_score, test_score,
    tp, tn, fp, fn,
    dataset_size, num_features, imbalance_ratio,
    baseline_accuracy=0.5, baseline_f1=0.3
):
    """
    Диагностика модели по метрикам
    
    Args:
        accuracy, precision, recall, f1_score, roc_auc: метрики качества
        train_score, test_score: качество на train/test
        tp, tn, fp, fn: матрица ошибок
        dataset_size: размер датасета
        num_features: число признаков
        imbalance_ratio: степень дисбаланса классов
        baseline_accuracy, baseline_f1: baseline метрики
        
    Returns:
        словарь с диагнозом
    """
    # Загрузка модели
    trainer = MetaModelTrainer(model_dir='models')
    
    try:
        trainer.load_model('meta_model.pkl')
    except FileNotFoundError:
        print("✗ Meta-model not found. Please run main.py first to train the model.")
        return None
    
    # Вычисление дополнительных признаков
    train_test_gap = train_score - test_score
    
    f1_vs_baseline = f1_score / baseline_f1 if baseline_f1 > 0 else f1_score / 0.01
    accuracy_vs_baseline = accuracy / baseline_accuracy if baseline_accuracy > 0 else accuracy / 0.01
    
    fp_rate = fp / (fp + tn) if (fp + tn) > 0 else 0
    fn_rate = fn / (fn + tp) if (fn + tp) > 0 else 0
    
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    balanced_accuracy = (sensitivity + specificity) / 2
    
    precision_recall_gap = abs(precision - recall)
    fp_fn_ratio = fp / fn if fn > 0 else (fp if fp > 0 else 1)
    
    # Формирование вектора признаков
    features_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'roc_auc': roc_auc,
        'train_score': train_score,
        'test_score': test_score,
        'train_test_gap': train_test_gap,
        'f1_vs_baseline': f1_vs_baseline,
        'accuracy_vs_baseline': accuracy_vs_baseline,
        'fp_rate': fp_rate,
        'fn_rate': fn_rate,
        'tp': tp,
        'tn': tn,
        'fp': fp,
        'fn': fn,
        'specificity': specificity,
        'balanced_accuracy': balanced_accuracy,
        'dataset_size': dataset_size,
        'num_features': num_features,
        'imbalance_ratio': imbalance_ratio,
        'precision_recall_gap': precision_recall_gap,
        'fp_fn_ratio': fp_fn_ratio
    }
    
    # Диагностика
    diagnosis = trainer.diagnose_model(features_dict)
    
    return diagnosis


def print_diagnosis(diagnosis):
    """Вывод диагноза в консоль"""
    
    print("\n" + "="*80)
    print("MODEL QUALITY DIAGNOSIS")
    print("="*80)
    
    # Статус
    status_symbol = {
        'GOOD': '✓',
        'WARNING': '⚠',
        'CRITICAL': '✗'
    }
    
    symbol = status_symbol.get(diagnosis['status'], '?')
    print(f"\nStatus: {symbol} {diagnosis['status']}")
    print(f"Message: {diagnosis['message']}")
    print(f"Number of detected issues: {diagnosis['num_issues']}")
    
    # Проблемы
    print("\nDetected Problems:")
    print("-"*80)
    
    problems = [
        ('overfitting', 'Overfitting (переобучение)'),
        ('underfitting', 'Underfitting (недообучение)'),
        ('class_imbalance_issue', 'Class Imbalance Issue (проблемы с дисбалансом)'),
        ('low_precision', 'Low Precision (низкая точность)'),
        ('low_recall', 'Low Recall (низкая полнота)')
    ]
    
    for key, description in problems:
        if diagnosis[key]:
            print(f"  ✗ {description}")
        else:
            print(f"  ✓ {description}")
    
    # Рекомендации
    print("\nRecommendations:")
    print("-"*80)
    
    if diagnosis['overfitting']:
        print("  • Overfitting detected:")
        print("    - Add regularization (L1/L2)")
        print("    - Reduce model complexity")
        print("    - Increase training data")
        print("    - Use cross-validation")
    
    if diagnosis['underfitting']:
        print("  • Underfitting detected:")
        print("    - Increase model complexity")
        print("    - Add more features")
        print("    - Reduce regularization")
        print("    - Train longer")
    
    if diagnosis['class_imbalance_issue']:
        print("  • Class imbalance issue detected:")
        print("    - Use class weights")
        print("    - Apply SMOTE or other resampling")
        print("    - Adjust classification threshold")
        print("    - Use stratified sampling")
    
    if diagnosis['low_precision']:
        print("  • Low precision detected:")
        print("    - Increase classification threshold")
        print("    - Review false positives")
        print("    - Add more discriminative features")
    
    if diagnosis['low_recall']:
        print("  • Low recall detected:")
        print("    - Decrease classification threshold")
        print("    - Review false negatives")
        print("    - Balance classes")
    
    if diagnosis['num_issues'] == 0:
        print("  ✓ Model looks good! Ready for production.")
    
    print("="*80 + "\n")


def main():
    """Главная функция для CLI"""
    
    parser = argparse.ArgumentParser(
        description='Diagnose ML model quality using META-ML system'
    )
    
    # Метрики
    parser.add_argument('--accuracy', type=float, required=True, help='Model accuracy')
    parser.add_argument('--precision', type=float, required=True, help='Model precision')
    parser.add_argument('--recall', type=float, required=True, help='Model recall')
    parser.add_argument('--f1', type=float, required=True, help='Model F1-score')
    parser.add_argument('--roc-auc', type=float, required=True, help='Model ROC-AUC')
    
    # Train/test
    parser.add_argument('--train-score', type=float, required=True, help='Score on training set')
    parser.add_argument('--test-score', type=float, required=True, help='Score on test set')
    
    # Матрица ошибок
    parser.add_argument('--tp', type=int, required=True, help='True Positives')
    parser.add_argument('--tn', type=int, required=True, help='True Negatives')
    parser.add_argument('--fp', type=int, required=True, help='False Positives')
    parser.add_argument('--fn', type=int, required=True, help='False Negatives')
    
    # Характеристики датасета
    parser.add_argument('--dataset-size', type=int, required=True, help='Dataset size')
    parser.add_argument('--num-features', type=int, required=True, help='Number of features')
    parser.add_argument('--imbalance-ratio', type=float, required=True, 
                       help='Imbalance ratio (minority class proportion)')
    
    # Baseline (опционально)
    parser.add_argument('--baseline-accuracy', type=float, default=0.5, 
                       help='Baseline accuracy (default: 0.5)')
    parser.add_argument('--baseline-f1', type=float, default=0.3, 
                       help='Baseline F1-score (default: 0.3)')
    
    args = parser.parse_args()
    
    # Диагностика
    diagnosis = diagnose_from_metrics(
        accuracy=args.accuracy,
        precision=args.precision,
        recall=args.recall,
        f1_score=args.f1,
        roc_auc=args.roc_auc,
        train_score=args.train_score,
        test_score=args.test_score,
        tp=args.tp,
        tn=args.tn,
        fp=args.fp,
        fn=args.fn,
        dataset_size=args.dataset_size,
        num_features=args.num_features,
        imbalance_ratio=args.imbalance_ratio,
        baseline_accuracy=args.baseline_accuracy,
        baseline_f1=args.baseline_f1
    )
    
    if diagnosis:
        print_diagnosis(diagnosis)


if __name__ == '__main__':
    # Пример использования без CLI
    print("Example usage:")
    print("\nCommand line:")
    print("  python diagnose.py \\")
    print("    --accuracy 0.85 --precision 0.80 --recall 0.75 --f1 0.77 --roc-auc 0.88 \\")
    print("    --train-score 0.95 --test-score 0.85 \\")
    print("    --tp 150 --tn 180 --fp 20 --fn 50 \\")
    print("    --dataset-size 400 --num-features 20 --imbalance-ratio 0.4")
    
    print("\n\nProgrammatic usage:")
    print("""
from diagnose import diagnose_from_metrics, print_diagnosis

diagnosis = diagnose_from_metrics(
    accuracy=0.85, precision=0.80, recall=0.75, f1_score=0.77, roc_auc=0.88,
    train_score=0.95, test_score=0.85,
    tp=150, tn=180, fp=20, fn=50,
    dataset_size=400, num_features=20, imbalance_ratio=0.4
)

print_diagnosis(diagnosis)
    """)
