from plistlib import load

from sklearn.pipeline import Pipeline
from preprocessing import Preprocessor
from sklearn.feature_extraction.text import TfidfVectorizer
from model_factory import ModelFactory
from config_loader import load_config
config = load_config()




class PipelineBuilder:
    @staticmethod
    def build_pipeline(model_name, config):
        pipeline = Pipeline([('preprocess', Preprocessor()), ('tfidf',
                    TfidfVectorizer(
                    max_features=config["vectorizer"]["max_features"],
                   ngram_range=tuple(config["vectorizer"]["ngram_range"]),
                   stop_words=config["vectorizer"]["stop_words"])),
                  ('model', ModelFactory.get_model(model_name, config))])

        return pipeline