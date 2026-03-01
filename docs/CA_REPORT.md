# Multi-Label Email Classification - Continuous Assessment
## Engineering Evaluating Artificial Intelligence

---

## Design Decision 1: Chained Multi-Output Classification

### Architecture Sketch

```
┌─────────────────────────────────────────────────────────────────────┐
│                         MAIN CONTROLLER                              │
└────────────┬────────────────────────────────────────────────────────┘
             │
             ├──────────────────────────────────────────────────────┐
             │                                                      │
             v                                                      v
┌────────────────────────┐                          ┌────────────────────────┐
│   DATA PREPROCESSING   │                          │   FEATURE EXTRACTION   │
│                        │                          │                        │
│  ┌──────────────────┐  │                          │  ┌──────────────────┐  │
│  │   DataLoader     │  │                          │  │FeatureExtractor  │  │
│  └──────────────────┘  │                          │  └──────────────────┘  │
│  ┌──────────────────┐  │                          │                        │
│  │TextPreprocessor  │  │                          │   TF-IDF Vectorizer    │
│  │  - NoiseRemover  │  │                          │                        │
│  │  - Translator    │  │                          └────────────────────────┘
│  │  - Lemmatizer    │  │                                      │
│  └──────────────────┘  │                                      │
└────────────────────────┘                                      │
             │                                                  │
             └──────────────────────┬───────────────────────────┘
                                    │
                                    v
                    ┌───────────────────────────────┐
                    │   MultiLabelModelData         │
                    │                               │
                    │  - X_train, X_test            │
                    │  - y_type2_train/test         │
                    │  - y_type3_train/test         │
                    │  - y_type4_train/test         │
                    └───────────────────────────────┘
                                    │
                                    v
                    ┌───────────────────────────────┐
                    │ ChainedMultiOutputClassifier  │
                    │                               │
                    │  Label Creation:              │
                    │  Type2+Type3+Type4            │
                    │                               │
                    │  Single RandomForest Model    │
                    │  predicts combined labels     │
                    └───────────────────────────────┘
                                    │
                                    v
                    ┌───────────────────────────────┐
                    │      EVALUATION               │
                    │                               │
                    │  1. Type 2 accuracy           │
                    │  2. Type 2+3 accuracy         │
                    │  3. Type 2+3+4 accuracy       │
                    └───────────────────────────────┘
```

### Key Characteristics

1. **Single Model Instance**: One RandomForest classifier handles all label combinations
2. **Chained Labels**: Labels are concatenated (e.g., "Suggestion+Payment+Subscription cancellation")
3. **Sequential Evaluation**: Accuracy measured at each level of the chain
4. **Dependency Modeling**: Implicitly models dependencies through combined labels

---

## Design Decision 2: Hierarchical Modeling

### Architecture Sketch

```
┌─────────────────────────────────────────────────────────────────────┐
│                         MAIN CONTROLLER                              │
└────────────┬────────────────────────────────────────────────────────┘
             │
             ├──────────────────────────────────────────────────────┐
             │                                                      │
             v                                                      v
┌────────────────────────┐                          ┌────────────────────────┐
│   DATA PREPROCESSING   │                          │   FEATURE EXTRACTION   │
│                        │                          │                        │
│  ┌──────────────────┐  │                          │  ┌──────────────────┐  │
│  │   DataLoader     │  │                          │  │FeatureExtractor  │  │
│  └──────────────────┘  │                          │  └──────────────────┘  │
│  ┌──────────────────┐  │                          │                        │
│  │TextPreprocessor  │  │                          │   TF-IDF Vectorizer    │
│  │  - NoiseRemover  │  │                          │                        │
│  │  - Translator    │  │                          └────────────────────────┘
│  │  - Lemmatizer    │  │                                      │
│  └──────────────────┘  │                                      │
└────────────────────────┘                                      │
             │                                                  │
             └──────────────────────┬───────────────────────────┘
                                    │
                                    v
                    ┌───────────────────────────────┐
                    │   MultiLabelModelData         │
                    │                               │
                    │  - X_train, X_test            │
                    │  - y_type2_train/test         │
                    │  - y_type3_train/test         │
                    │  - y_type4_train/test         │
                    └───────────────────────────────┘
                                    │
                                    v
                    ┌───────────────────────────────┐
                    │  HierarchicalClassifier       │
                    └───────────────────────────────┘
                                    │
                    ┌───────────────┴───────────────┐
                    │                               │
                    v                               │
        ┌───────────────────────┐                   │
        │   ROOT NODE           │                   │
        │   (Type 2 Classifier) │                   │
        │                       │                   │
        │   RandomForest        │                   │
        │   All training data   │                   │
        └───────────────────────┘                   │
                    │                               │
        ┌───────────┴───────────┐                   │
        │                       │                   │
        v                       v                   │
┌───────────────┐       ┌───────────────┐           │
│ Type 3 Node   │       │ Type 3 Node   │           │
│ (Type2=A)     │       │ (Type2=B)     │  ...      │
│               │       │               │           │
│ RandomForest  │       │ RandomForest  │           │
│ Filtered data │       │ Filtered data │           │
└───────────────┘       └───────────────┘           │
        │                       │                   │
    ┌───┴───┐               ┌───┴───┐               │
    │       │               │       │               │
    v       v               v       v               │
┌────────┐ ┌────────┐   ┌────────┐ ┌────────┐      │
│Type 4  │ │Type 4  │   │Type 4  │ │Type 4  │      │
│Node    │ │Node    │   │Node    │ │Node    │ ...  │
│(T2=A,  │ │(T2=A,  │   │(T2=B,  │ │(T2=B,  │      │
│ T3=X)  │ │ T3=Y)  │   │ T3=X)  │ │ T3=Y)  │      │
│        │ │        │   │        │ │        │      │
│RF      │ │RF      │   │RF      │ │RF      │      │
│Filtered│ │Filtered│   │Filtered│ │Filtered│      │
└────────┘ └────────┘   └────────┘ └────────┘      │
                                                    │
                    ┌───────────────────────────────┘
                    │
                    v
        ┌───────────────────────────┐
        │      EVALUATION           │
        │                           │
        │  1. Type 2 accuracy       │
        │  2. Type 3 accuracy       │
        │  3. Type 4 accuracy       │
        │  4. Hierarchical accuracy │
        └───────────────────────────┘
```

### Key Characteristics

1. **Multiple Model Instances**: One model per class combination at each level
2. **Data Filtering**: Each node trains on filtered subset based on parent predictions
3. **Tree Structure**: Hierarchical tree of classifiers
4. **Independent Evaluation**: Each level evaluated independently plus hierarchical metrics

---

## Components, Connectors, and Data Elements

### Design Decision 1: Chained Multi-Output

| Element Type | Name | Description | Role |
|-------------|------|-------------|------|
| **Component** | DataLoader | Loads CSV data and selects features | Major |
| **Component** | TextPreprocessor | Cleans, translates, and lemmatizes text | Major |
| **Component** | FeatureExtractor | Converts text to TF-IDF vectors | Major |
| **Component** | MultiLabelModelData | Encapsulates train/test splits for all labels | Major |
| **Component** | ChainedMultiOutputClassifier | Single model for chained label prediction | Major |
| **Connector** | Data Pipeline | Sequential data flow from loading to prediction | Major |
| **Connector** | Label Concatenation | Combines Type2+Type3+Type4 into single labels | Major |
| **Data Element** | Raw DataFrame | CSV data with text and labels | Major |
| **Data Element** | Processed Text | Cleaned and lemmatized text | Minor |
| **Data Element** | Feature Matrix (X) | TF-IDF vectors | Major |
| **Data Element** | Chained Labels (y) | Combined label strings | Major |

### Design Decision 2: Hierarchical Modeling

| Element Type | Name | Description | Role |
|-------------|------|-------------|------|
| **Component** | DataLoader | Loads CSV data and selects features | Major |
| **Component** | TextPreprocessor | Cleans, translates, and lemmatizes text | Major |
| **Component** | FeatureExtractor | Converts text to TF-IDF vectors | Major |
| **Component** | MultiLabelModelData | Encapsulates train/test splits for all labels | Major |
| **Component** | HierarchicalClassifier | Manages tree of model nodes | Major |
| **Component** | HierarchicalNode | Individual classifier at each tree level | Major |
| **Connector** | Data Pipeline | Sequential data flow from loading to prediction | Major |
| **Connector** | Hierarchical Filtering | Filters data based on parent predictions | Major |
| **Connector** | Tree Traversal | Navigates from root to leaf for predictions | Major |
| **Data Element** | Raw DataFrame | CSV data with text and labels | Major |
| **Data Element** | Processed Text | Cleaned and lemmatized text | Minor |
| **Data Element** | Feature Matrix (X) | TF-IDF vectors | Major |
| **Data Element** | Filtered Datasets | Subsets for each node | Major |
| **Data Element** | Separate Labels | Type2, Type3, Type4 as independent arrays | Major |

---

## Implementation Details

### SOLID Principles Applied

1. **Single Responsibility Principle**
   - Each class has one clear purpose
   - DataLoader: data loading
   - TextPreprocessor: text cleaning
   - FeatureExtractor: feature engineering
   - Classifiers: model training and prediction

2. **Open/Closed Principle**
   - Easy to add new preprocessing steps
   - Easy to add new classifier types
   - Extensible without modifying existing code

3. **Liskov Substitution Principle**
   - Both classifiers can be used interchangeably
   - Same interface for training and evaluation

4. **Interface Segregation Principle**
   - Minimal interfaces for each component
   - No forced dependencies on unused methods

5. **Dependency Inversion Principle**
   - Components depend on abstractions (data structures)
   - Not tightly coupled to specific implementations

### Key Differences Between Designs

| Aspect | Chained Multi-Output | Hierarchical Modeling |
|--------|---------------------|----------------------|
| Model Count | 1 | N (based on class combinations) |
| Training Data | Full dataset | Filtered subsets |
| Label Format | Combined strings | Separate arrays |
| Prediction | Single pass | Tree traversal |
| Complexity | Lower | Higher |
| Scalability | Better for many classes | Better for class dependencies |
| Memory | Lower | Higher |

---

## Usage

### Running Chained Multi-Output
```bash
python main_chained.py
```

### Running Hierarchical Modeling
```bash
python main_hierarchical.py
```

### Running Comparison
```bash
python main_comparison.py
```

### Running Tests
```bash
python run_tests.py
```

---

## Project Structure

```
CA/
├── email_classifier_ca/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessor.py
│   ├── feature_extractor.py
│   ├── model_data.py
│   ├── chained_classifier.py
│   └── hierarchical_classifier.py
├── tests/
│   ├── test_model_data.py
│   ├── test_chained_classifier.py
│   └── test_hierarchical_classifier.py
├── docs/
│   └── CA_REPORT.md (this file)
├── main_chained.py
├── main_hierarchical.py
├── main_comparison.py
├── run_tests.py
├── requirements.txt
└── AppGallery.csv
```

---

## Conclusion

Both design decisions successfully implement multi-label classification with different trade-offs:

- **Chained Multi-Output**: Simpler, more efficient, single model
- **Hierarchical Modeling**: More complex, models dependencies explicitly, multiple specialized models

The choice depends on:
- Dataset size
- Number of classes
- Computational resources
- Importance of modeling label dependencies
