from sklearn.feature_extraction.text import TfidfVectorizer


class FeatureExtractor:
    def __init__(self, max_features=5000):
        self.vectorizer = TfidfVectorizer(max_features=max_features)
    
    def extract_features(self, df):
        return self.vectorizer.fit_transform(df['x']).toarray()
    
    def transform(self, df):
        return self.vectorizer.transform(df['x']).toarray()
