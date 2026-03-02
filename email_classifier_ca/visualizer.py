import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path


class Visualizer:
    def __init__(self, output_dir='results'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        sns.set_style("whitegrid")
    
    def plot_accuracy_comparison(self, chained_results, hierarchical_results):
        categories = ['Type 2', 'Type 2+3', 'Full']
        chained_acc = [
            chained_results['type2']['accuracy'],
            chained_results['type2_type3']['accuracy'],
            chained_results['type2_type3_type4']['accuracy']
        ]
        hierarchical_acc = [
            hierarchical_results['hierarchical']['type2_accuracy'],
            hierarchical_results['hierarchical']['type2_type3_accuracy'],
            hierarchical_results['hierarchical']['full_accuracy']
        ]
        
        x = np.arange(len(categories))
        width = 0.35
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.bar(x - width/2, chained_acc, width, label='Chained')
        ax.bar(x + width/2, hierarchical_acc, width, label='Hierarchical')
        
        ax.set_xlabel('Classification Level')
        ax.set_ylabel('Accuracy')
        ax.set_title('Accuracy Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels(categories)
        ax.legend()
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'accuracy_comparison.png', dpi=300)
        plt.close()
        
        print(f"Saved: {self.output_dir / 'accuracy_comparison.png'}")
    
    def plot_performance_comparison(self, metrics):
        designs = ['Chained', 'Hierarchical']
        train_times = [
            metrics['Chained Training Time'],
            metrics['Hierarchical Training Time']
        ]
        pred_times = [
            metrics['Chained Prediction Time'],
            metrics['Hierarchical Prediction Time']
        ]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        ax1.bar(designs, train_times)
        ax1.set_ylabel('Time (seconds)')
        ax1.set_title('Training Time')
        
        ax2.bar(designs, pred_times)
        ax2.set_ylabel('Time (seconds)')
        ax2.set_title('Prediction Time')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'performance_comparison.png', dpi=300)
        plt.close()
        
        print(f"Saved: {self.output_dir / 'performance_comparison.png'}")
    
    def plot_confusion_matrix(self, y_true, y_pred, title, filename):
        from sklearn.metrics import confusion_matrix
        
        labels = sorted(set(y_true) | set(y_pred))
        cm = confusion_matrix(y_true, y_pred, labels=labels)
        
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_xlabel('Predicted')
        ax.set_ylabel('Actual')
        ax.set_title(title)
        
        plt.tight_layout()
        plt.savefig(self.output_dir / filename, dpi=300)
        plt.close()
        
        print(f"Saved: {self.output_dir / filename}")
    
    def plot_model_complexity(self, chained_count, hierarchical_count):
        designs = ['Chained', 'Hierarchical']
        model_counts = [chained_count, hierarchical_count]
        
        fig, ax = plt.subplots(figsize=(8, 6))
        ax.bar(designs, model_counts)
        ax.set_ylabel('Number of Models')
        ax.set_title('Model Complexity')
        
        plt.tight_layout()
        plt.savefig(self.output_dir / 'model_complexity.png', dpi=300)
        plt.close()
        
        print(f"Saved: {self.output_dir / 'model_complexity.png'}")
