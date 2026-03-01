import time
import numpy as np
from email_classifier_ca import (
    DataLoader, TextPreprocessor, FeatureExtractor,
    MultiLabelModelData, ChainedMultiOutputClassifier, HierarchicalClassifier
)


class PerformanceMetrics:
    def __init__(self):
        self.metrics = {}
    
    def measure_time(self, name, func):
        start = time.time()
        result = func()
        elapsed = time.time() - start
        self.metrics[name] = elapsed
        return result
    
    def print_metrics(self):
        print("\n" + "="*80)
        print("PERFORMANCE METRICS")
        print("="*80)
        for name, value in self.metrics.items():
            print(f"{name}: {value:.4f} seconds")


def main():
    print("Loading and preprocessing data...")
    loader = DataLoader("AppGallery.csv")
    df = loader.load_data().select_features().get_data()
    
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess(df)
    
    extractor = FeatureExtractor()
    X = extractor.extract_features(df)
    
    model_data = MultiLabelModelData(
        X=X,
        y_type2=df['type2'].to_numpy(),
        y_type3=df['type3'].to_numpy(),
        y_type4=df['type4'].to_numpy()
    )
    model_data.prepare_splits()
    
    metrics = PerformanceMetrics()
    
    print("\n" + "="*80)
    print("DESIGN DECISION 1: CHAINED MULTI-OUTPUT")
    print("="*80)
    
    chained = ChainedMultiOutputClassifier(model_data, n_estimators=100)
    metrics.measure_time("Chained Training Time", chained.train)
    
    def chained_predict():
        return chained.predict(model_data.X_test)
    
    metrics.measure_time("Chained Prediction Time", chained_predict)
    chained_results = chained.evaluate()
    
    print("\n" + "="*80)
    print("DESIGN DECISION 2: HIERARCHICAL MODELING")
    print("="*80)
    
    hierarchical = HierarchicalClassifier(model_data, n_estimators=100)
    metrics.measure_time("Hierarchical Training Time", hierarchical.train)
    
    def hierarchical_predict():
        return hierarchical.predict(model_data.X_test)
    
    metrics.measure_time("Hierarchical Prediction Time", hierarchical_predict)
    hierarchical_results = hierarchical.evaluate()
    
    metrics.print_metrics()
    
    print("\n" + "="*80)
    print("ACCURACY COMPARISON")
    print("="*80)
    print(f"\nChained Multi-Output:")
    print(f"  Type 2: {chained_results['type2']['accuracy']:.4f}")
    print(f"  Type 2+3: {chained_results['type2_type3']['accuracy']:.4f}")
    print(f"  Full: {chained_results['type2_type3_type4']['accuracy']:.4f}")
    
    print(f"\nHierarchical Modeling:")
    print(f"  Type 2: {hierarchical_results['hierarchical']['type2_accuracy']:.4f}")
    print(f"  Type 2+3: {hierarchical_results['hierarchical']['type2_type3_accuracy']:.4f}")
    print(f"  Full: {hierarchical_results['hierarchical']['full_accuracy']:.4f}")
    
    print("\n" + "="*80)
    print("RESOURCE COMPARISON")
    print("="*80)
    print(f"\nModel Count:")
    print(f"  Chained: 1")
    print(f"  Hierarchical: {1 + len(hierarchical.type2_nodes) + len(hierarchical.type3_nodes)}")
    
    training_speedup = metrics.metrics['Hierarchical Training Time'] / metrics.metrics['Chained Training Time']
    prediction_speedup = metrics.metrics['Hierarchical Prediction Time'] / metrics.metrics['Chained Prediction Time']
    
    print(f"\nSpeed Comparison:")
    print(f"  Training: Chained is {training_speedup:.2f}x faster")
    print(f"  Prediction: Chained is {prediction_speedup:.2f}x faster")


if __name__ == "__main__":
    main()
