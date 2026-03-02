import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class MultiLabelModelData:
    def __init__(self, X, y_type2, y_type3, y_type4, test_size=0.20, random_state=0):
        self.X = X
        self.y_type2 = y_type2
        self.y_type3 = y_type3
        self.y_type4 = y_type4
        self.test_size = test_size
        self.random_state = random_state
        
        self.X_train = None
        self.X_test = None
        self.y_type2_train = None
        self.y_type2_test = None
        self.y_type3_train = None
        self.y_type3_test = None
        self.y_type4_train = None
        self.y_type4_test = None
    
    def prepare_splits(self):
        X_filtered, y2_filtered, y3_filtered, y4_filtered = self._filter_small_classes()
        
        self.X_train, self.X_test, self.y_type2_train, self.y_type2_test, \
        self.y_type3_train, self.y_type3_test, self.y_type4_train, self.y_type4_test = \
            train_test_split(
                X_filtered, y2_filtered, y3_filtered, y4_filtered,
                test_size=self.test_size,
                random_state=self.random_state
            )
        
        return self
    
    def _filter_small_classes(self, min_samples=3):
        y2_series = pd.Series(self.y_type2)
        class_counts = y2_series.value_counts()
        valid_classes = class_counts[class_counts >= min_samples].index
        mask = y2_series.isin(valid_classes)
        
        return (
            self.X[mask],
            self.y_type2[mask],
            self.y_type3[mask],
            self.y_type4[mask]
        )
