# Continuous Assessment Submission Summary

## Student Information
- Course: Engineering Evaluating Artificial Intelligence
- Assessment: Continuous Assessment - Multi-Label Email Classification
- Date: March 2026

## Implementation Overview

This submission implements both design decisions for multi-label email classification as specified in the assessment requirements.

## Deliverables

### 1. Architecture Sketches (Steps 1-2)
Location: `docs/CA_REPORT.md`

- **Design Decision 1 Sketch**: Complete ASCII diagram showing chained multi-output architecture
- **Design Decision 2 Sketch**: Complete ASCII diagram showing hierarchical modeling architecture

Both sketches include:
- All components and their relationships
- Data flow paths
- Model structures
- Evaluation pipelines

### 2. Components Identification (Steps 3-4)
Location: `docs/CA_REPORT.md` - Components Table

**Design Decision 1 Components:**
- DataLoader (Major)
- TextPreprocessor (Major)
- FeatureExtractor (Major)
- MultiLabelModelData (Major)
- ChainedMultiOutputClassifier (Major)

**Design Decision 2 Components:**
- DataLoader (Major)
- TextPreprocessor (Major)
- FeatureExtractor (Major)
- MultiLabelModelData (Major)
- HierarchicalClassifier (Major)
- HierarchicalNode (Major)

### 3. Connectors Identification (Steps 5-6)
Location: `docs/CA_REPORT.md` - Components Table

**Design Decision 1 Connectors:**
- Data Pipeline (Major)
- Label Concatenation (Major)

**Design Decision 2 Connectors:**
- Data Pipeline (Major)
- Hierarchical Filtering (Major)
- Tree Traversal (Major)

### 4. Data Elements Identification (Steps 7-8)
Location: `docs/CA_REPORT.md` - Components Table

**Design Decision 1 Data Elements:**
- Raw DataFrame (Major)
- Processed Text (Minor)
- Feature Matrix X (Major)
- Chained Labels y (Major)

**Design Decision 2 Data Elements:**
- Raw DataFrame (Major)
- Processed Text (Minor)
- Feature Matrix X (Major)
- Filtered Datasets (Major)
- Separate Labels (Major)

### 5. Full Working Implementation (Step 9)
Location: Root directory and `email_classifier_ca/` package

**Implemented Files:**
- `email_classifier_ca/__init__.py`: Package initialization
- `email_classifier_ca/data_loader.py`: Data loading component
- `email_classifier_ca/preprocessor.py`: Text preprocessing
- `email_classifier_ca/feature_extractor.py`: TF-IDF feature extraction
- `email_classifier_ca/model_data.py`: Multi-label data encapsulation
- `email_classifier_ca/chained_classifier.py`: Design Decision 1 implementation
- `email_classifier_ca/hierarchical_classifier.py`: Design Decision 2 implementation

**Executable Scripts:**
- `main_chained.py`: Run Design Decision 1
- `main_hierarchical.py`: Run Design Decision 2
- `main_comparison.py`: Compare both approaches

**Tests:**
- `tests/test_model_data.py`: Data preparation tests
- `tests/test_chained_classifier.py`: Chained classifier tests
- `tests/test_hierarchical_classifier.py`: Hierarchical classifier tests
- `run_tests.py`: Test runner

## Key Features

### Modularity
- Separation of concerns between data loading, preprocessing, feature extraction, and modeling
- Easy to modify preprocessing without affecting models
- Easy to add new models without changing data pipeline

### SOLID Principles
- **Single Responsibility**: Each class has one clear purpose
- **Open/Closed**: Extensible without modification
- **Liskov Substitution**: Classifiers are interchangeable
- **Interface Segregation**: Minimal interfaces
- **Dependency Inversion**: Depends on abstractions

### Testing
- Comprehensive unit tests for all components
- Test coverage for both design decisions
- Easy to run with `python run_tests.py`

### Documentation
- Complete README with usage examples
- Full architecture report with sketches
- Inline code documentation
- Clear project structure

## Design Decision Comparison

### Design Decision 1: Chained Multi-Output
**Approach**: Single RandomForest model predicting combined labels (Type2+Type3+Type4)

**Advantages:**
- Simpler architecture
- Lower memory usage
- Faster training
- Single model to maintain

**Evaluation Metrics:**
- Type 2 accuracy
- Type 2+3 combined accuracy
- Full chain accuracy (Type 2+3+4)

### Design Decision 2: Hierarchical Modeling
**Approach**: Tree of RandomForest models with data filtering at each level

**Advantages:**
- Explicit dependency modeling
- Specialized models per class combination
- Better for complex hierarchies
- Independent level evaluation

**Evaluation Metrics:**
- Type 2 accuracy
- Type 3 accuracy
- Type 4 accuracy
- Hierarchical accuracy (cascading)

## How to Run

### Installation
```bash
cd CA
pip install -r requirements.txt
```

### Run Design Decision 1
```bash
python main_chained.py
```

### Run Design Decision 2
```bash
python main_hierarchical.py
```

### Compare Both Approaches
```bash
python main_comparison.py
```

### Run Tests
```bash
python run_tests.py
```

## Version Control

The implementation uses Git for version control. All commits follow best practices:
- Clear commit messages
- Logical commit structure
- Incremental development

## Files for Submission

1. **Documentation**: `docs/CA_REPORT.md` (contains all sketches and tables)
2. **Source Code**: `email_classifier_ca/` directory
3. **Tests**: `tests/` directory
4. **Executables**: `main_*.py` files
5. **Configuration**: `requirements.txt`, `README.md`

## Rubric Completion

| Step | Task | Status | Location |
|------|------|--------|----------|
| 1 | Design Sketch for Design Choice 1 | ✓ Complete | docs/CA_REPORT.md |
| 2 | Design Sketch for Design Choice 2 | ✓ Complete | docs/CA_REPORT.md |
| 3 | Components for Design Choice 1 | ✓ Complete | docs/CA_REPORT.md |
| 4 | Components for Design Choice 2 | ✓ Complete | docs/CA_REPORT.md |
| 5 | Connectors for Design Choice 1 | ✓ Complete | docs/CA_REPORT.md |
| 6 | Connectors for Design Choice 2 | ✓ Complete | docs/CA_REPORT.md |
| 7 | Data Elements for Design Choice 1 | ✓ Complete | docs/CA_REPORT.md |
| 8 | Data Elements for Design Choice 2 | ✓ Complete | docs/CA_REPORT.md |
| 9 | Full Working Implementation | ✓ Complete | email_classifier_ca/ |

## Notes

- Implementation builds on Week 4 exercise as suggested
- Both design decisions fully implemented and tested
- Code follows professional standards with minimal comments
- Modular architecture with strong SOLID principles
- Comprehensive testing coverage
- Clear documentation and usage examples

## Contact

For questions about this implementation, please refer to the documentation in `docs/CA_REPORT.md` or the README.md file.
