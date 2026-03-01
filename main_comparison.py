from email_classifier_ca import (
    DataLoader, TextPreprocessor, FeatureExtractor,
    MultiLabelModelData, ChainedMultiOutputClassifier, HierarchicalClassifier
)


def main():
    print("="*80)
    print("MULTI-LABEL EMAIL CLASSIFICATION - DESIGN COMPARISON")
    print("="*80)
    
    print("\nLoading data...")
    loader = DataLoader("AppGallery.csv")
    df = loader.load_data().select_features().get_data()
    
    print(f"Dataset shape: {df.shape}")
    
    print("\nPreprocessing text...")
    preprocessor = TextPreprocessor()
    df = preprocessor.preprocess(df)
    
    print("\nExtracting features...")
    extractor = FeatureExtractor()
    X = extractor.extract_features(df)
    
    print("\nPreparing multi-label data...")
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
    chained_classifier = ChainedMultiOutputClassifier(model_data)
    chained_classifier.train()
    chained_results = chained_classifier.evaluate()
    chained_classifier.print_results()
    
    print("\n" + "="*80)
    print("DESIGN DECISION 2: HIERARCHICAL MODELING")
    print("="*80)
    hierarchical_classifier = HierarchicalClassifier(model_data)
    hierarchical_classifier.train()
    hierarchical_results = hierarchical_classifier.evaluate()
    hierarchical_classifier.print_results()
    
    print("\n" + "="*80)
    print("COMPARISON SUMMARY")
    print("="*80)
    print(f"\nChained Multi-Output:")
    print(f"  Type 2 Accuracy: {chained_results['type2']['accuracy']:.4f}")
    print(f"  Type 2+3 Accuracy: {chained_results['type2_type3']['accuracy']:.4f}")
    print(f"  Full Chain Accuracy: {chained_results['type2_type3_type4']['accuracy']:.4f}")
    
    print(f"\nHierarchical Modeling:")
    print(f"  Type 2 Accuracy: {hierarchical_results['hierarchical']['type2_accuracy']:.4f}")
    print(f"  Type 2+3 Accuracy: {hierarchical_results['hierarchical']['type2_type3_accuracy']:.4f}")
    print(f"  Full Hierarchy Accuracy: {hierarchical_results['hierarchical']['full_accuracy']:.4f}")


if __name__ == "__main__":
    main()
