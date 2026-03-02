import unittest
import numpy as np
from email_classifier_ca.error_analyzer import ErrorAnalyzer


class TestErrorAnalyzer(unittest.TestCase):
    def setUp(self):
        self.y_true = np.array(['A', 'B', 'A', 'B', 'A'])
        self.y_pred = np.array(['A', 'A', 'A', 'B', 'B'])
    
    def test_analyze_errors(self):
        analyzer = ErrorAnalyzer(self.y_true, self.y_pred)
        errors = analyzer.analyze_errors()
        self.assertEqual(errors.sum(), 2)
    
    def test_error_distribution(self):
        analyzer = ErrorAnalyzer(self.y_true, self.y_pred)
        try:
            analyzer.error_distribution()
        except Exception as e:
            self.fail(f"error_distribution raised {e}")
    
    def test_confusion_analysis(self):
        analyzer = ErrorAnalyzer(self.y_true, self.y_pred, labels=['A', 'B'])
        try:
            analyzer.confusion_analysis()
        except Exception as e:
            self.fail(f"confusion_analysis raised {e}")


if __name__ == '__main__':
    unittest.main()
