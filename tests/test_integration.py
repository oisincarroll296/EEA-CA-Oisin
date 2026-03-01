import unittest
import numpy as np
import pandas as pd
from email_classifier_ca import (
    DataLoader, TextPreprocessor, FeatureExtractor,
    MultiLabelModelData, ChainedMultiOutputClassifier, HierarchicalClassifier
)


class TestEndToEndPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_data = pd.DataFrame({
            'Interaction content': [
                'I need help with my account',
                'How do I reset my password',
                'The app is not working',
                'I want a refund',
                'Great service thank you'
            ] * 20,
            'Type 2': ['Problem/Fault'] * 50 + ['Suggestion'] * 50,
            'Type 3': ['Account'] * 50 + ['General'] * 50,
            'Type 4': ['Login'] * 50 + ['Feedback'] * 50
        })
        cls.test_data.to_csv('test_data.csv', index=False)
    
    def test_full_chained_pipeline(self):
        loader = DataLoader('test_data.csv')
        df = loader.load_data()
        df.data = df.data[['Interaction content', 'Type 2', 'Type 3', 'Type 4']]
        df.data.columns = ['x', 'type2', 'type3', 'type4']
        df.data = df.data.dropna()
        
        X = np.random.rand(len(df.data), 100)
        
        model_data = MultiLabelModelData(
            X=X,
            y_type2=df.data['type2'].to_numpy(),
            y_type3=df.data['type3'].to_numpy(),
            y_type4=df.data['type4'].to_numpy()
        )
        model_data.prepare_splits()
        
        classifier = ChainedMultiOutputClassifier(model_data, n_estimators=10)
        classifier.train()
        
        predictions = classifier.predict(model_data.X_test)
        self.assertEqual(len(predictions), len(model_data.X_test))
        
        results = classifier.evaluate()
        self.assertIn('type2', results)
        self.assertIn('accuracy', results['type2'])
    
    def test_full_hierarchical_pipeline(self):
        loader = DataLoader('test_data.csv')
        df = loader.load_data()
        df.data = df.data[['Interaction content', 'Type 2', 'Type 3', 'Type 4']]
        df.data.columns = ['x', 'type2', 'type3', 'type4']
        df.data = df.data.dropna()
        
        X = np.random.rand(len(df.data), 100)
        
        model_data = MultiLabelModelData(
            X=X,
            y_type2=df.data['type2'].to_numpy(),
            y_type3=df.data['type3'].to_numpy(),
            y_type4=df.data['type4'].to_numpy()
        )
        model_data.prepare_splits()
        
        classifier = HierarchicalClassifier(model_data, n_estimators=10)
        classifier.train()
        
        predictions = classifier.predict(model_data.X_test)
        self.assertEqual(len(predictions), len(model_data.X_test))
        
        results = classifier.evaluate()
        self.assertIn('hierarchical', results)
    
    @classmethod
    def tearDownClass(cls):
        import os
        if os.path.exists('test_data.csv'):
            os.remove('test_data.csv')


if __name__ == '__main__':
    unittest.main()
