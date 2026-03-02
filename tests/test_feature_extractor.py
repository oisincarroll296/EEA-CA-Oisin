import unittest
import pandas as pd
from email_classifier_ca.feature_extractor import FeatureExtractor


class TestFeatureExtractor(unittest.TestCase):
    def setUp(self):
        self.df = pd.DataFrame({
            'x': ['hello world', 'test message', 'another example']
        })
    
    def test_initialization(self):
        extractor = FeatureExtractor(max_features=100)
        self.assertIsNotNone(extractor.vectorizer)
    
    def test_extract_features(self):
        extractor = FeatureExtractor(max_features=10)
        X = extractor.extract_features(self.df)
        self.assertEqual(X.shape[0], 3)
        self.assertLessEqual(X.shape[1], 10)
    
    def test_transform(self):
        extractor = FeatureExtractor(max_features=10)
        extractor.extract_features(self.df)
        
        new_df = pd.DataFrame({'x': ['new message']})
        X_new = extractor.transform(new_df)
        self.assertEqual(X_new.shape[0], 1)


if __name__ == '__main__':
    unittest.main()
