from email_classifier_ca import (
    DataLoader, TextPreprocessor, FeatureExtractor,
    MultiLabelModelData, ChainedMultiOutputClassifier
)


def main():
    print("Loading data...")
    loader = DataLoader("AppGallery.csv")
    df = loader.load_data().select_features().get_data()
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    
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
    
    print("\nTraining Chained Multi-Output Classifier...")
    classifier = ChainedMultiOutputClassifier(model_data)
    classifier.train()
    
    print("\nEvaluating model...")
    classifier.print_results()


if __name__ == "__main__":
    main()
