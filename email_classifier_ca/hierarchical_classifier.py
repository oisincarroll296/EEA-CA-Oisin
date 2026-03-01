import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report


class HierarchicalNode:
    def __init__(self, level, parent_class=None, n_estimators=1000, random_state=0):
        self.level = level
        self.parent_class = parent_class
        self.model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
        self.children = {}
    
    def train(self, X, y):
        self.model.fit(X, y)
    
    def predict(self, X):
        return self.model.predict(X)


class HierarchicalClassifier:
    def __init__(self, model_data, n_estimators=1000, random_state=0):
        self.model_data = model_data
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        self.root = None
        self.type2_nodes = {}
        self.type3_nodes = {}
    
    def train(self):
        self._train_type2()
        self._train_type3_hierarchy()
        self._train_type4_hierarchy()
        return self
    
    def _train_type2(self):
        self.root = HierarchicalNode(
            level='type2',
            n_estimators=self.n_estimators,
            random_state=self.random_state
        )
        self.root.train(self.model_data.X_train, self.model_data.y_type2_train)
    
    def _train_type3_hierarchy(self):
        type2_classes = np.unique(self.model_data.y_type2_train)
        
        for type2_class in type2_classes:
            mask = self.model_data.y_type2_train == type2_class
            X_filtered = self.model_data.X_train[mask]
            y_filtered = self.model_data.y_type3_train[mask]
            
            if len(np.unique(y_filtered)) > 1:
                node = HierarchicalNode(
                    level='type3',
                    parent_class=type2_class,
                    n_estimators=self.n_estimators,
                    random_state=self.random_state
                )
                node.train(X_filtered, y_filtered)
                self.type2_nodes[type2_class] = node
    
    def _train_type4_hierarchy(self):
        for type2_class, type3_node in self.type2_nodes.items():
            mask_type2 = self.model_data.y_type2_train == type2_class
            type3_classes = np.unique(self.model_data.y_type3_train[mask_type2])
            
            for type3_class in type3_classes:
                mask = (self.model_data.y_type2_train == type2_class) & \
                       (self.model_data.y_type3_train == type3_class)
                X_filtered = self.model_data.X_train[mask]
                y_filtered = self.model_data.y_type4_train[mask]
                
                if len(np.unique(y_filtered)) > 1:
                    node = HierarchicalNode(
                        level='type4',
                        parent_class=(type2_class, type3_class),
                        n_estimators=self.n_estimators,
                        random_state=self.random_state
                    )
                    node.train(X_filtered, y_filtered)
                    self.type3_nodes[(type2_class, type3_class)] = node
    
    def predict(self, X):
        predictions = []
        
        for i in range(X.shape[0]):
            x_sample = X[i:i+1]
            
            type2_pred = self.root.predict(x_sample)[0]
            
            type3_pred = None
            if type2_pred in self.type2_nodes:
                type3_pred = self.type2_nodes[type2_pred].predict(x_sample)[0]
            else:
                type3_pred = self._get_default_type3(type2_pred)
            
            type4_pred = None
            if (type2_pred, type3_pred) in self.type3_nodes:
                type4_pred = self.type3_nodes[(type2_pred, type3_pred)].predict(x_sample)[0]
            else:
                type4_pred = self._get_default_type4(type2_pred, type3_pred)
            
            predictions.append({
                'type2': type2_pred,
                'type3': type3_pred,
                'type4': type4_pred
            })
        
        return predictions
    
    def _get_default_type3(self, type2_class):
        mask = self.model_data.y_type2_train == type2_class
        if mask.sum() > 0:
            return pd.Series(self.model_data.y_type3_train[mask]).mode()[0]
        return pd.Series(self.model_data.y_type3_train).mode()[0]
    
    def _get_default_type4(self, type2_class, type3_class):
        mask = (self.model_data.y_type2_train == type2_class) & \
               (self.model_data.y_type3_train == type3_class)
        if mask.sum() > 0:
            return pd.Series(self.model_data.y_type4_train[mask]).mode()[0]
        return pd.Series(self.model_data.y_type4_train).mode()[0]
    
    def evaluate(self):
        predictions = self.predict(self.model_data.X_test)
        
        y_pred_type2 = np.array([p['type2'] for p in predictions])
        y_pred_type3 = np.array([p['type3'] for p in predictions])
        y_pred_type4 = np.array([p['type4'] for p in predictions])
        
        results = {
            'type2': self._evaluate_level(self.model_data.y_type2_test, y_pred_type2),
            'type3': self._evaluate_level(self.model_data.y_type3_test, y_pred_type3),
            'type4': self._evaluate_level(self.model_data.y_type4_test, y_pred_type4),
            'hierarchical': self._evaluate_hierarchical(predictions)
        }
        
        return results
    
    def _evaluate_level(self, y_true, y_pred):
        accuracy = accuracy_score(y_true, y_pred)
        report = classification_report(y_true, y_pred, zero_division=0)
        return {'accuracy': accuracy, 'report': report}
    
    def _evaluate_hierarchical(self, predictions):
        correct_type2 = 0
        correct_type2_type3 = 0
        correct_all = 0
        total = len(predictions)
        
        for i, pred in enumerate(predictions):
            if pred['type2'] == self.model_data.y_type2_test[i]:
                correct_type2 += 1
                
                if pred['type3'] == self.model_data.y_type3_test[i]:
                    correct_type2_type3 += 1
                    
                    if pred['type4'] == self.model_data.y_type4_test[i]:
                        correct_all += 1
        
        return {
            'type2_accuracy': correct_type2 / total,
            'type2_type3_accuracy': correct_type2_type3 / total,
            'full_accuracy': correct_all / total
        }
    
    def print_results(self):
        results = self.evaluate()
        
        print("\n" + "="*80)
        print("HIERARCHICAL CLASSIFICATION RESULTS")
        print("="*80)
        
        print("\n--- TYPE 2 CLASSIFICATION ---")
        print(f"Accuracy: {results['type2']['accuracy']:.4f}")
        print(results['type2']['report'])
        
        print("\n--- TYPE 3 CLASSIFICATION ---")
        print(f"Accuracy: {results['type3']['accuracy']:.4f}")
        print(results['type3']['report'])
        
        print("\n--- TYPE 4 CLASSIFICATION ---")
        print(f"Accuracy: {results['type4']['accuracy']:.4f}")
        print(results['type4']['report'])
        
        print("\n--- HIERARCHICAL ACCURACY ---")
        print(f"Type 2 Only: {results['hierarchical']['type2_accuracy']:.4f}")
        print(f"Type 2 + Type 3: {results['hierarchical']['type2_type3_accuracy']:.4f}")
        print(f"Type 2 + Type 3 + Type 4: {results['hierarchical']['full_accuracy']:.4f}")
