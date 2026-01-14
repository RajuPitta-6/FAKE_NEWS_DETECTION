# Data preprocessor
import re
from sklearn.base import BaseEstimator, TransformerMixin
import pandas as pd

class Preprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None, ):
        return self

    def transform(self,x):
        x = x.copy()

        if isinstance(x, list):
            x = pd.Series(x)
        elif isinstance(x, pd.DataFrame):

            x = x.iloc[:,0]

        x = x.apply(self.clean_text)

        return x

    def clean_text(self, text):
        text = text.lower()
        text = re.sub(r"[^a-z\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text
