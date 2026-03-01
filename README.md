# Multi-Label Email Classification - Continuous Assessment

A modular Python implementation comparing two architectural approaches for multi-label email classification.

## Overview

This project implements and compares two design decisions for multi-label classification of customer support emails:

1. **Chained Multi-Output Classification**: Single model predicting combined labels
2. **Hierarchical Modeling**: Tree of specialized models with filtered data

## Features

- Modular architecture following SOLID principles
- Support for multi-label classification (Type 2, Type 3, Type 4)
- Comprehensive preprocessing pipeline
- Two distinct architectural approaches
- Full test coverage
- Performance comparison tools
- **Error analysis utilities**
- **Configuration management**
- **Critical trade-offs analysis**
- **Academic references and grounding**

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### Run Enhanced Evaluation (Recommended)
```bash
python main_enhanced.py
```
This runs both designs with:
- Performance benchmarking
- Error analysis
- Critical comparison
- Recommendations

### Run Chained Multi-Output Classifier
```bash
python main_chained.py
```

### Run Hierarchical Classifier
```bash
python main_hierarchical.py
```

### Compare Both Approaches
```bash
python main_comparison.py
```

### Performance Benchmarking
```bash
python benchmark.py
```

### Run Tests
```bash
python run_tests.py
```

## Architecture

### Design Decision 1: Chained Multi-Output

Single RandomForest model predicts combined labels (Type2+Type3+Type4).

**Advantages:**
- Simple architecture
- Lower memory footprint
- Faster training
- Single model to maintain

**Evaluation:**
- Type 2 accuracy
- Type 2+3 combined accuracy
- Full chain accuracy

### Design Decision 2: Hierarchical Modeling

Tree of RandomForest models where each level filters data based on parent predictions.

**Advantages:**
- Explicit dependency modeling
- Specialized models per class combination
- Better for complex hierarchies
- Independent level evaluation

**Evaluation:**
- Individual level accuracies
- Hierarchical accuracy metrics

## Project Structure

```
CA/
├── email_classifier_ca/          # Main package
│   ├── __init__.py
│   ├── data_loader.py           # Data loading
│   ├── preprocessor.py          # Text preprocessing
│   ├── feature_extractor.py     # TF-IDF extraction
│   ├── model_data.py            # Data encapsulation
│   ├── chained_classifier.py    # Design Decision 1
│   └── hierarchical_classifier.py # Design Decision 2
│
├── tests/                        # Unit tests
│   ├── test_model_data.py
│   ├── test_chained_classifier.py
│   └── test_hierarchical_classifier.py
│
├── docs/                         # Documentation
│   ├── CA_REPORT.md             # Full report with sketches
│   └── ARCHITECTURE_ANALYSIS.md # Critical trade-offs analysis
│
├── main_enhanced.py             # Enhanced evaluation (recommended)
├── main_chained.py              # Run chained classifier
├── main_hierarchical.py         # Run hierarchical classifier
├── main_comparison.py           # Compare both approaches
├── benchmark.py                 # Performance benchmarking
├── run_tests.py                 # Test runner
├── requirements.txt             # Dependencies
└── AppGallery.csv              # Dataset
```

## Usage Examples

### Basic Usage

```python
from email_classifier_ca import (
    DataLoader, TextPreprocessor, FeatureExtractor,
    MultiLabelModelData, ChainedMultiOutputClassifier
)

# Load and preprocess data
loader = DataLoader("AppGallery.csv")
df = loader.load_data().select_features().get_data()

preprocessor = TextPreprocessor()
df = preprocessor.preprocess(df)

# Extract features
extractor = FeatureExtractor()
X = extractor.extract_features(df)

# Prepare model data
model_data = MultiLabelModelData(
    X=X,
    y_type2=df['type2'].to_numpy(),
    y_type3=df['type3'].to_numpy(),
    y_type4=df['type4'].to_numpy()
)
model_data.prepare_splits()

# Train and evaluate
classifier = ChainedMultiOutputClassifier(model_data)
classifier.train()
classifier.print_results()
```

### Hierarchical Classifier

```python
from email_classifier_ca import HierarchicalClassifier

# Same data preparation as above...

classifier = HierarchicalClassifier(model_data)
classifier.train()
classifier.print_results()
```

## SOLID Principles

This implementation follows SOLID principles:

- **Single Responsibility**: Each class has one clear purpose
- **Open/Closed**: Easy to extend without modification
- **Liskov Substitution**: Classifiers are interchangeable
- **Interface Segregation**: Minimal, focused interfaces
- **Dependency Inversion**: Depends on abstractions

## Testing

The project includes comprehensive unit tests:

```bash
python run_tests.py
```

Tests cover:
- Data loading and preprocessing
- Model data preparation
- Chained classifier functionality
- Hierarchical classifier functionality

## Performance Metrics

Both approaches provide:
- Accuracy scores at each level
- Classification reports
- Confusion matrices
- Hierarchical accuracy metrics

## Dependencies

- numpy >= 1.24.0
- pandas >= 2.0.0
- scikit-learn >= 1.3.0
- stanza >= 1.5.0
- transformers >= 4.30.0
- torch >= 2.0.0

## Documentation

Full documentation including architecture sketches and component diagrams is available in `docs/CA_REPORT.md`.

## License

Academic project for Engineering Evaluating Artificial Intelligence course.

## Authors

Student submission for Continuous Assessment.
