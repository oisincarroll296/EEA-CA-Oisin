import re
import stanza
from transformers import MarianMTModel, MarianTokenizer


class NoiseRemover:
    def __init__(self):
        self.patterns = [
            (r'http\S+|www\S+', ''),
            (r'[^\w\s]', ''),
            (r'\d+', ''),
            (r'\s+', ' ')
        ]
    
    def remove(self, text):
        for pattern, replacement in self.patterns:
            text = re.sub(pattern, replacement, text)
        return text.strip()


class Translator:
    def __init__(self, model_name='Helsinki-NLP/opus-mt-mul-en'):
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model = MarianMTModel.from_pretrained(model_name)
    
    def translate(self, text):
        tokens = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=512)
        translated = self.model.generate(**tokens)
        return self.tokenizer.decode(translated[0], skip_special_tokens=True)


class Lemmatizer:
    def __init__(self):
        stanza.download('en', verbose=False)
        self.nlp = stanza.Pipeline('en', processors='tokenize,lemma', verbose=False)
    
    def lemmatize(self, text):
        doc = self.nlp(text)
        return ' '.join([word.lemma for sent in doc.sentences for word in sent.words])


class TextPreprocessor:
    def __init__(self):
        self.noise_remover = NoiseRemover()
        self.translator = Translator()
        self.lemmatizer = Lemmatizer()
    
    def preprocess(self, df):
        df['x'] = df['x'].apply(self.noise_remover.remove)
        df['x'] = df['x'].apply(self.translator.translate)
        df['x'] = df['x'].apply(self.lemmatizer.lemmatize)
        return df
