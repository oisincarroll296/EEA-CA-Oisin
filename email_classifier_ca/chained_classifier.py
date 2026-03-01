import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class ChainedMultiOutputClassifier:
    def __init__(self, model_data, n_estimators=1000, random_state=0):
        self.model_data = model_data
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        self.model = None
        self.y_train_chained = None
        self.y_test_chained = None
    
    def train(self):
        self._prepare_chained_labels()
        
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state
        )
        
        self.model.fit(self.model_data.X_train, self.y_train_chained)
        return self
    
    def _prepare_chained_labels(self):
        self.y_train_chained = self._create_chained_labels(
            self.model_data.y_type2_train,
            self.model_data.y_type3_train,
            self.model_data.y_type4_train
        )
        
        self.y_test_chained = self._create_chained_labels(
            self.model_data.y_type2_test,
            self.model_data.y_type3_test,
            self.model_data.y_type4_test
        )
    
    def _create_chained_labels(self, type2, type3, type4):
        return np.array([
            f"{t2}+{t3}+{t4}"
            for t2, t3, t4 in zip(type2, type3, type4)
        ])
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self):
        y_pred = self.predict(self.model_data.X_test)
        
        results = {
            'type2': self._evaluate_type2(y_pred),
            'type2_type3': self._evaluate_type2_type3(y_pred),
            'type2_type3_type4': self._evaluate_full_chain(y_pred)
        }
        
        return results
    
    def _evaluate_type2(self, y_pred):
        y_pred_type2 = np.array([label.split('+')[0] for label in y_pred])
        y_true_type2 = self.model_data.y_type2_test
        
        accuracy = accuracy_score(y_true_type2, y_pred_type2)
        report = classification_report(y_true_type2, y_pred_type2, zero_division=0)
        
        return {'accuracy': accuracy, 'report': report}
    
    def _evaluate_type2_type3(self, y_pred):
        y_pred_combined = np.array(['+'.join(label.split('+')[:2]) for label in y_pred])
        y_true_combined = np.array([
            f"{t2}+{t3}"
            for t2, t3 in zip(self.model_data.y_type2_test, self.model_data.y_type3_test)
        ])
        
        accuracy = accuracy_score(y_true_combined, y_pred_combined)
        report = classification_report(y_true_combined, y_pred_combined, zero_division=0)
        
        return {'accuracy': accuracy, 'report': report}
    
    def _evaluate_full_chain(self, y_pred):
        accuracy = accuracy_score(self.y_test_chained, y_pred)
        report = classification_report(self.y_test_chained, y_pred, zero_division=0)
        
        return {'accuracy': accuracy, 'report': report}
    
    def print_results(self):
        results = self.evaluate()
        
        print("\n" + "="*80)
        print("CHAINED MULTI-OUTPUT CLASSIFICATION RESULTS")
        print("="*80)
        
        print("\n--- TYPE 2 CLASSIFICATION ---")
        print(f"Accuracy: {results['type2']['accuracy']:.4f}")
        print(results['type2']['report'])
        
        print("\n--- TYPE 2 + TYPE 3 CLASSIFICATION ---")
        print(f"Accuracy: {results['type2_type3']['accuracy']:.4f}")
        print(results['type2_type3']['report'])
        
        print("\n--- TYPE 2 + TYPE 3 + TYPE 4 CLASSIFICATION ---")
        print(f"Accuracy: {results['type2_type3_type4']['accuracy']:.4f}")
        print(results['type2_type3_type4']['report'])
