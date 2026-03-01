import unittest
import numpy as np
from email_classifier_ca.chained_classifier import ChainedMultiOutputClassifier
from email_classifier_ca.model_data import MultiLabelModelData


class TestChainedClassifier(unittest.TestCase):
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
        classifier = ChainedMultiOutputClassifier(self.model_data)
        self.assertIsNotNone(classifier)
    
    def test_train(self):
        classifier = ChainedMultiOutputClassifier(self.model_data, n_estimators=10)
        classifier.train()
        self.assertIsNotNone(classifier.model)
    
    def test_predict(self):
        classifier = ChainedMultiOutputClassifier(self.model_data, n_estimators=10)
        classifier.train()
        predictions = classifier.predict(self.model_data.X_test)
        self.assertEqual(len(predictions), len(self.model_data.X_test))


if __name__ == '__main__':
    unittest.main()
