import unittest
from unittest.mock import Mock, patch, MagicMock
import pandas as pd
from email_classifier_ca.preprocessor import NoiseRemover, Translator, Lemmatizer, TextPreprocessor


class TestNoiseRemover(unittest.TestCase):
    def setUp(self):
        self.remover = NoiseRemover()
    
    def test_remove_urls(self):
        text = "Check http://example.com for info"
        result = self.remover.remove(text)
        self.assertNotIn("http://", result)
    
    def test_remove_punctuation(self):
        text = "Hello, world!"
        result = self.remover.remove(text)
        self.assertNotIn(",", result)
        self.assertNotIn("!", result)
    
    def test_remove_numbers(self):
        text = "Call 123-456-7890"
        result = self.remover.remove(text)
        self.assertNotIn("123", result)
    
    def test_normalize_whitespace(self):
        text = "Too    many     spaces"
        result = self.remover.remove(text)
        self.assertNotIn("    ", result)


class TestTranslator(unittest.TestCase):
    @patch('email_classifier_ca.preprocessor.MarianTokenizer')
    @patch('email_classifier_ca.preprocessor.MarianMTModel')
    def test_initialization(self, mock_model, mock_tokenizer):
        translator = Translator()
        self.assertIsNotNone(translator.tokenizer)
        self.assertIsNotNone(translator.model)
    
    @patch('email_classifier_ca.preprocessor.MarianTokenizer')
    @patch('email_classifier_ca.preprocessor.MarianMTModel')
    def test_translate(self, mock_model_class, mock_tokenizer_class):
        mock_tokenizer = Mock()
        mock_model = Mock()
        
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        mock_model_class.from_pretrained.return_value = mock_model
        
        mock_tokenizer.return_value = {'input_ids': Mock()}
        mock_model.generate.return_value = [Mock()]
        mock_tokenizer.decode.return_value = "translated text"
        
        translator = Translator()
        result = translator.translate("test text")
        
        self.assertEqual(result, "translated text")
        mock_tokenizer.assert_called()
        mock_model.generate.assert_called()


class TestLemmatizer(unittest.TestCase):
    @patch('email_classifier_ca.preprocessor.stanza.download')
    @patch('email_classifier_ca.preprocessor.stanza.Pipeline')
    def test_initialization(self, mock_pipeline, mock_download):
        lemmatizer = Lemmatizer()
        mock_download.assert_called_once()
        mock_pipeline.assert_called_once()
    
    @patch('email_classifier_ca.preprocessor.stanza.download')
    @patch('email_classifier_ca.preprocessor.stanza.Pipeline')
    def test_lemmatize(self, mock_pipeline_class, mock_download):
        mock_doc = Mock()
        mock_sentence = Mock()
        mock_word1 = Mock()
        mock_word2 = Mock()
        
        mock_word1.lemma = "run"
        mock_word2.lemma = "fast"
        mock_sentence.words = [mock_word1, mock_word2]
        mock_doc.sentences = [mock_sentence]
        
        mock_pipeline = Mock()
        mock_pipeline.return_value = mock_doc
        mock_pipeline_class.return_value = mock_pipeline
        
        lemmatizer = Lemmatizer()
        result = lemmatizer.lemmatize("running fast")
        
        self.assertEqual(result, "run fast")


class TestTextPreprocessor(unittest.TestCase):
    @patch('email_classifier_ca.preprocessor.Lemmatizer')
    @patch('email_classifier_ca.preprocessor.Translator')
    @patch('email_classifier_ca.preprocessor.NoiseRemover')
    def test_initialization(self, mock_noise, mock_translator, mock_lemmatizer):
        preprocessor = TextPreprocessor()
        self.assertIsNotNone(preprocessor.noise_remover)
        self.assertIsNotNone(preprocessor.translator)
        self.assertIsNotNone(preprocessor.lemmatizer)
    
    @patch('email_classifier_ca.preprocessor.Lemmatizer')
    @patch('email_classifier_ca.preprocessor.Translator')
    @patch('email_classifier_ca.preprocessor.NoiseRemover')
    def test_preprocess(self, mock_noise_class, mock_translator_class, mock_lemmatizer_class):
        mock_noise = Mock()
        mock_translator = Mock()
        mock_lemmatizer = Mock()
        
        mock_noise_class.return_value = mock_noise
        mock_translator_class.return_value = mock_translator
        mock_lemmatizer_class.return_value = mock_lemmatizer
        
        mock_noise.remove.return_value = "cleaned"
        mock_translator.translate.return_value = "translated"
        mock_lemmatizer.lemmatize.return_value = "lemmatized"
        
        preprocessor = TextPreprocessor()
        df = pd.DataFrame({'x': ['test text']})
        result = preprocessor.preprocess(df)
        
        self.assertEqual(result['x'].iloc[0], "lemmatized")
        mock_noise.remove.assert_called()
        mock_translator.translate.assert_called()
        mock_lemmatizer.lemmatize.assert_called()


if __name__ == '__main__':
    unittest.main()
