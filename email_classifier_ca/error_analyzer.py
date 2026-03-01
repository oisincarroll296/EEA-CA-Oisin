import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix


class ErrorAnalyzer:
    def __init__(self, y_true, y_pred, labels=None):
        self.y_true = y_true
        self.y_pred = y_pred
        self.labels = labels
    
    def analyze_errors(self):
        errors = self.y_true != self.y_pred
        error_rate = errors.sum() / len(errors)
        
        print(f"\nError Rate: {error_rate:.4f}")
        print(f"Total Errors: {errors.sum()} / {len(errors)}")
        
        return errors
    
    def error_distribution(self):
        df = pd.DataFrame({
            'true': self.y_true,
            'pred': self.y_pred,
            'error': self.y_true != self.y_pred
        })
        
        print("\nErrors by True Class:")
        error_by_class = df[df['error']].groupby('true').size()
        total_by_class = df.groupby('true').size()
        error_rates = (error_by_class / total_by_class * 100).round(2)
        
        for cls, rate in error_rates.items():
            print(f"  {cls}: {rate}%")
    
    def confusion_analysis(self):
        cm = confusion_matrix(self.y_true, self.y_pred, labels=self.labels)
        
        print("\nMost Common Misclassifications:")
        errors = []
        for i, true_label in enumerate(self.labels or np.unique(self.y_true)):
            for j, pred_label in enumerate(self.labels or np.unique(self.y_pred)):
                if i != j and cm[i, j] > 0:
                    errors.append((true_label, pred_label, cm[i, j]))
        
        errors.sort(key=lambda x: x[2], reverse=True)
        for true_label, pred_label, count in errors[:5]:
            print(f"  {true_label} → {pred_label}: {count} times")
