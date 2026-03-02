import unittest
import pandas as pd
import os
from email_classifier_ca.data_loader import DataLoader


class TestDataLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.test_file = 'test_loader.csv'
        df = pd.DataFrame({
            'Interaction content': ['test1', 'test2', 'test3'],
            'Type 2': ['A', 'B', 'A'],
            'Type 3': ['X', 'Y', 'X'],
            'Type 4': ['1', '2', '1']
        })
        df.to_csv(cls.test_file, index=False)
    
    def test_load_data(self):
        loader = DataLoader(self.test_file)
        loader.load_data()
        self.assertIsNotNone(loader.data)
        self.assertEqual(len(loader.data), 3)
    
    def test_select_features(self):
        loader = DataLoader(self.test_file)
        loader.load_data().select_features()
        self.assertIn('x', loader.data.columns)
        self.assertIn('type2', loader.data.columns)
        self.assertEqual(len(loader.data.columns), 4)
    
    def test_get_data(self):
        loader = DataLoader(self.test_file)
        df = loader.load_data().select_features().get_data()
        self.assertIsInstance(df, pd.DataFrame)
        self.assertEqual(len(df), 3)
    
    @classmethod
    def tearDownClass(cls):
        if os.path.exists(cls.test_file):
            os.remove(cls.test_file)


if __name__ == '__main__':
    unittest.main()
