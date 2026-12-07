"""Lightweight 'Name That LLM' classifier for the demo.

TF-IDF (word + character n-grams) + ~135 stylometric features + logistic regression.
Settings were chosen on folds 0-1 of the frozen CV: the opener / punctuation-sequence TF-IDF
blocks used in Week 3 lowered accuracy here, and a stylometry weight of 0.5 worked best.
This is a simplified version of the Week 2-3 pipeline: CPU only, fast, and small
enough to load in a web app. It does not use the GPU-heavy LLM features of Weeks 4-8.
"""
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import StandardScaler, Normalizer

from stylometry import extract_advanced_stylometrics


def family_of(label: str) -> str:
    """'claude-opus-5' -> 'claude', 'qwen3.8-max' -> 'qwen3.8'."""
    return label.split("-")[0]


class NameThatLLMClassifier:
    def __init__(self, C: float = 20.0, style_weight: float = 0.5):
        self.C = C
        self.style_weight = style_weight

    def _build(self):
        self.v_word = TfidfVectorizer(ngram_range=(1, 2), token_pattern=r"(?u)\b\w+\b|[^\w\s]",
                                      lowercase=False, sublinear_tf=True, min_df=2,
                                      max_features=100_000, dtype=np.float32)
        self.v_char = TfidfVectorizer(ngram_range=(1, 5), analyzer="char", lowercase=False,
                                      sublinear_tf=True, min_df=3, max_features=150_000,
                                      dtype=np.float32)
        self.scaler, self.norm = StandardScaler(), Normalizer(norm="l2")

    def _features(self, texts, fit: bool):
        texts = list(texts)
        sty, _, _ = extract_advanced_stylometrics(texts)
        if fit:
            self.style_columns_ = list(sty.columns)
            parts = [self.v_word.fit_transform(texts), self.v_char.fit_transform(texts)]
            X_sty = self.norm.fit_transform(self.scaler.fit_transform(sty.values)) * self.style_weight
        else:
            sty = sty.reindex(columns=self.style_columns_, fill_value=0.0)
            parts = [self.v_word.transform(texts), self.v_char.transform(texts)]
            X_sty = self.norm.transform(self.scaler.transform(sty.values)) * self.style_weight
        return hstack(parts + [csr_matrix(X_sty)], format="csr")

    def fit(self, texts, labels):
        self._build()
        X = self._features(texts, fit=True)
        # One-vs-rest liblinear, as in the original Week 2-3 pipeline. Wrapped explicitly because
        # scikit-learn >= 1.8 no longer applies one-vs-rest automatically for liblinear.
        self.clf = OneVsRestClassifier(
            LogisticRegression(C=self.C, max_iter=300, solver="liblinear", random_state=42), n_jobs=-1)
        self.clf.fit(X, np.asarray(labels))
        self.classes_ = self.clf.classes_
        return self

    def predict_proba(self, texts):
        p = self.clf.predict_proba(self._features(texts, fit=False))
        return p / p.sum(axis=1, keepdims=True)  # liblinear is one-vs-rest; renormalise

    def predict(self, texts):
        return self.classes_[self.predict_proba(texts).argmax(axis=1)]
