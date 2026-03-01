import unittest
import numpy as np
from email_classifier_ca.hierarchical_classifier import HierarchicalClassifier
from email_classifier_ca.model_data import MultiLabelModelData


class TestHierarchicalClassifier(unittest.TestCase):
    def setUp(self):
        self.X = np.random.rand(100, 50)
        self.y_type2 = np.array(['A'] * 50 + ['B'] * 50)
        self.y_type3 = np.array(['X'] * 50 + ['Y'] * 50)
        self.y_type4 = np.array(['1'] * 50 + ['2'] * 50)
        
        self.model_data = MultiLabelModelData(
            self.X, self.y_type2, self.y_type3, self.y_type4
        )
        self.model_data.prepare_splits()
    
    def test_initialization(self):
        classifier = HierarchicalClassifier(self.model_data)
        self.assertIsNotNone(classifier)
    
    def test_train(self):
        classifier = HierarchicalClassifier(self.model_data, n_estimators=10)
        classifier.train()
        self.assertIsNotNone(classifier.root)
    
    def test_predict(self):
        classifier = HierarchicalClassifier(self.model_data, n_estimators=10)
        classifier.train()
        predictions = classifier.predict(self.model_data.X_test)
        self.assertEqual(len(predictions), len(self.model_data.X_test))


if __name__ == '__main__':
    unittest.main()
