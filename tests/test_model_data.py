import unittest
import numpy as np
from email_classifier_ca.model_data import MultiLabelModelData


class TestMultiLabelModelData(unittest.TestCase):
    def setUp(self):
        self.X = np.random.rand(100, 50)
        self.y_type2 = np.array(['A'] * 50 + ['B'] * 50)
        self.y_type3 = np.array(['X'] * 50 + ['Y'] * 50)
        self.y_type4 = np.array(['1'] * 50 + ['2'] * 50)
    
    def test_initialization(self):
        model_data = MultiLabelModelData(self.X, self.y_type2, self.y_type3, self.y_type4)
        self.assertIsNotNone(model_data)
        self.assertEqual(model_data.X.shape, (100, 50))
    
    def test_prepare_splits(self):
        model_data = MultiLabelModelData(self.X, self.y_type2, self.y_type3, self.y_type4)
        model_data.prepare_splits()
        
        self.assertIsNotNone(model_data.X_train)
        self.assertIsNotNone(model_data.X_test)
        self.assertIsNotNone(model_data.y_type2_train)
        self.assertIsNotNone(model_data.y_type2_test)


if __name__ == '__main__':
    unittest.main()
