from email_classifier_ca import (
    DataLoader, TextPreprocessor, FeatureExtractor,
    MultiLabelModelData, ChainedMultiOutputClassifier, HierarchicalClassifier,
    ErrorAnalyzer, Visualizer
)
import time
import numpy as np


def main():
    print("="*80)
    print("COMPREHENSIVE EVALUATION WITH ENHANCEMENTS")
    print("="*80)
    
    print("\n[1/5] Loading and preprocessing data...")
    loader = DataLoader("AppGallery.csv")
    df = loader.load_data().select_features().get_data()
    print(f"Dataset: {df.shape[0]} samples")
    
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
    
    print("\n" + "="*80)
    print("DESIGN DECISION 1: CHAINED MULTI-OUTPUT")
    print("="*80)
    
    print("\n[2/5] Training chained classifier...")
    start = time.time()
    chained = ChainedMultiOutputClassifier(model_data, n_estimators=100)
    chained.train()
    chained_train_time = time.time() - start
    
    print("\n[3/5] Evaluating chained classifier...")
    start = time.time()
    chained_pred = chained.predict(model_data.X_test)
    chained_pred_time = time.time() - start
    chained_results = chained.evaluate()
    
    print(f"\nAccuracy Results:")
    print(f"  Type 2: {chained_results['type2']['accuracy']:.4f}")
    print(f"  Type 2+3: {chained_results['type2_type3']['accuracy']:.4f}")
    print(f"  Full Chain: {chained_results['type2_type3_type4']['accuracy']:.4f}")
    
    print("\n--- Error Analysis for Type 2 ---")
    y_pred_type2 = np.array([label.split('+')[0] for label in chained_pred])
    analyzer = ErrorAnalyzer(model_data.y_type2_test, y_pred_type2)
    analyzer.analyze_errors()
    analyzer.error_distribution()
    
    print("\n" + "="*80)
    print("DESIGN DECISION 2: HIERARCHICAL MODELING")
    print("="*80)
    
    print("\n[4/5] Training hierarchical classifier...")
    start = time.time()
    hierarchical = HierarchicalClassifier(model_data, n_estimators=100)
    hierarchical.train()
    hierarchical_train_time = time.time() - start
    
    print("\n[5/5] Evaluating hierarchical classifier...")
    start = time.time()
    hierarchical_pred = hierarchical.predict(model_data.X_test)
    hierarchical_pred_time = time.time() - start
    hierarchical_results = hierarchical.evaluate()
    
    print(f"\nAccuracy Results:")
    print(f"  Type 2: {hierarchical_results['hierarchical']['type2_accuracy']:.4f}")
    print(f"  Type 2+3: {hierarchical_results['hierarchical']['type2_type3_accuracy']:.4f}")
    print(f"  Full Hierarchy: {hierarchical_results['hierarchical']['full_accuracy']:.4f}")
    
    print("\n--- Error Analysis for Type 2 ---")
    y_pred_hier_type2 = np.array([p['type2'] for p in hierarchical_pred])
    analyzer2 = ErrorAnalyzer(model_data.y_type2_test, y_pred_hier_type2)
    analyzer2.analyze_errors()
    analyzer2.error_distribution()
    
    print("\n" + "="*80)
    print("PERFORMANCE COMPARISON")
    print("="*80)
    
    print(f"\nTraining Time:")
    print(f"  Chained: {chained_train_time:.2f}s")
    print(f"  Hierarchical: {hierarchical_train_time:.2f}s")
    print(f"  Speedup: {hierarchical_train_time/chained_train_time:.2f}x (Chained faster)")
    
    print(f"\nPrediction Time:")
    print(f"  Chained: {chained_pred_time:.4f}s")
    print(f"  Hierarchical: {hierarchical_pred_time:.4f}s")
    print(f"  Speedup: {hierarchical_pred_time/chained_pred_time:.2f}x (Chained faster)")
    
    print(f"\nModel Complexity:")
    print(f"  Chained: 1 model")
    hierarchical_count = 1 + len(hierarchical.type2_nodes) + len(hierarchical.type3_nodes)
    print(f"  Hierarchical: {hierarchical_count} models")
    
    print("\n" + "="*80)
    print("GENERATING VISUALIZATIONS")
    print("="*80)
    
    viz = Visualizer()
    
    viz.plot_accuracy_comparison(chained_results, hierarchical_results)
    
    metrics = {
        'Chained Training Time': chained_train_time,
        'Hierarchical Training Time': hierarchical_train_time,
        'Chained Prediction Time': chained_pred_time,
        'Hierarchical Prediction Time': hierarchical_pred_time
    }
    viz.plot_performance_comparison(metrics)
    
    viz.plot_model_complexity(1, hierarchical_count)
    
    viz.plot_confusion_matrix(
        model_data.y_type2_test,
        y_pred_type2,
        'Chained Classifier - Type 2 Confusion Matrix',
        'confusion_matrix_chained.png'
    )
    
    viz.plot_confusion_matrix(
        model_data.y_type2_test,
        y_pred_hier_type2,
        'Hierarchical Classifier - Type 2 Confusion Matrix',
        'confusion_matrix_hierarchical.png'
    )
    
    print("\n" + "="*80)
    print("CRITICAL ANALYSIS SUMMARY")
    print("="*80)
    
    print("\nChained Multi-Output:")
    print("  ✓ Faster training and prediction")
    print("  ✓ Lower memory footprint")
    print("  ✓ Simpler deployment")
    print("  ✗ Less interpretable")
    
    print("\nHierarchical Modeling:")
    print("  ✓ Explicit dependency modeling")
    print("  ✓ More interpretable")
    print("  ✓ Independent level optimization")
    print("  ✗ Higher computational cost")
    
    print("\nRecommendation:")
    if chained_results['type2_type3_type4']['accuracy'] > hierarchical_results['hierarchical']['full_accuracy']:
        print("  → Chained Multi-Output performs better for this dataset")
    else:
        print("  → Hierarchical Modeling performs better for this dataset")
    
    print("\n" + "="*80)
    print("RESULTS SAVED")
    print("="*80)
    print("\nVisualizations saved in: results/")
    print("  - accuracy_comparison.png")
    print("  - performance_comparison.png")
    print("  - model_complexity.png")
    print("  - confusion_matrix_chained.png")
    print("  - confusion_matrix_hierarchical.png")
    
    print("\nFor detailed analysis, see:")
    print("  - docs/ARCHITECTURE_ANALYSIS.md")
    print("  - docs/CA_REPORT.md")


if __name__ == "__main__":
    main()
