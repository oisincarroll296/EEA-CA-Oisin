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
        
        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            random_state=self.random_state
        )
        
        self.model.fit(self.model_data.X_train, self.y_train_chained)
        return self
    
    def _create_chained_labels(self, type2, type3, type4):
        labels = []
        for t2, t3, t4 in zip(type2, type3, type4):
            labels.append(f"{t2}+{t3}+{t4}")
        return np.array(labels)
    
    def predict(self, X):
        return self.model.predict(X)
    
    def evaluate(self):
        y_pred = self.predict(self.model_data.X_test)
        
        y_pred_type2 = np.array([label.split('+')[0] for label in y_pred])
        y_true_type2 = self.model_data.y_type2_test
        type2_acc = accuracy_score(y_true_type2, y_pred_type2)
        type2_report = classification_report(y_true_type2, y_pred_type2, zero_division=0)
        
        y_pred_type2_type3 = np.array(['+'.join(label.split('+')[:2]) for label in y_pred])
        y_true_type2_type3 = np.array([f"{t2}+{t3}" for t2, t3 in 
                                       zip(self.model_data.y_type2_test, self.model_data.y_type3_test)])
        type2_type3_acc = accuracy_score(y_true_type2_type3, y_pred_type2_type3)
        type2_type3_report = classification_report(y_true_type2_type3, y_pred_type2_type3, zero_division=0)
        
        full_acc = accuracy_score(self.y_test_chained, y_pred)
        full_report = classification_report(self.y_test_chained, y_pred, zero_division=0)
        
        return {
            'type2': {'accuracy': type2_acc, 'report': type2_report},
            'type2_type3': {'accuracy': type2_type3_acc, 'report': type2_type3_report},
            'type2_type3_type4': {'accuracy': full_acc, 'report': full_report}
        }
    
    def print_results(self):
        results = self.evaluate()
        
        print("\n" + "="*80)
        print("CHAINED MULTI-OUTPUT RESULTS")
        print("="*80)
        
        print("\nType 2 Classification:")
        print(f"Accuracy: {results['type2']['accuracy']:.4f}")
        print(results['type2']['report'])
        
        print("\nType 2 + Type 3 Classification:")
        print(f"Accuracy: {results['type2_type3']['accuracy']:.4f}")
        print(results['type2_type3']['report'])
        
        print("\nFull Chain (Type 2 + Type 3 + Type 4):")
        print(f"Accuracy: {results['type2_type3_type4']['accuracy']:.4f}")
        print(results['type2_type3_type4']['report'])
