import pandas as pd


class DataLoader:
    def __init__(self, filepath):
        self.filepath = filepath
        self.data = None
    
    def load_data(self):
        self.data = pd.read_csv(self.filepath, encoding='utf-8')
        return self
    
    def select_features(self):
        self.data = self.data[['Interaction content', 'Type 2', 'Type 3', 'Type 4']]
        self.data.columns = ['x', 'type2', 'type3', 'type4']
        self.data = self.data.dropna()
        return self
    
    def get_data(self):
        return self.data
