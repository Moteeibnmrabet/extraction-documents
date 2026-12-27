"""Classification du type de document : TF-IDF + régression logistique, règles en secours."""
import re
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .. import config
from .models import Prediction

RULES = {
    "facture": [r"\bfacture\b", r"\binvoice\b", r"total\s*ttc", r"total\s*ht", r"\bsiret\b", r"\bice\b",
                r"date d.[ée]ch[ée]ance", r"\bn[°o]\s*de facture"],
    "recu": [r"\bticket\b", r"re[çc]u", r"\breceipt\b", r"\bcash\b", r"merci de votre visite", r"\bcaisse",
             r"\bchange\b", r"\bcb\b|carte bancaire"],
    "contrat": [r"\bcontrat\b", r"\bentre les soussign", r"\bci-apr[èe]s\b", r"\barticle\s+\d", r"\bclause\b",
                r"\bparties\b", r"\bbail\b", r"fait [àa] .{2,30}, le"],
}


def build_pipeline():
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, strip_accents="unicode", min_df=2,
                                 lowercase=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                                 strip_accents="unicode", min_df=2)),
    ])
    return Pipeline([("tfidf", features),
                     ("clf", LogisticRegression(C=10, max_iter=2000, class_weight="balanced"))])


class DocumentClassifier:
    def __init__(self, model_path=None):
        self.model_path = Path(model_path or config.MODEL_PATH)
        self.model = joblib.load(self.model_path) if self.model_path.exists() else None

    def predict(self, text):
        if self.model is not None and text.strip():
            proba = self.model.predict_proba([text])[0]
            i = int(proba.argmax())
            if proba[i] >= 0.5:
                return Prediction(str(self.model.classes_[i]), float(proba[i]), "model")
        return self.fallback_rules(text)

    def fallback_rules(self, text):
        t = text.lower()
        scores = {k: sum(1 for p in pats if re.search(p, t)) for k, pats in RULES.items()}
        label, best = max(scores.items(), key=lambda kv: kv[1])
        if best == 0:
            return Prediction("autre", 0.3, "rules")
        return Prediction(label, min(0.9, 0.4 + 0.1 * best), "rules")

    @staticmethod
    def train(texts, labels, path=None):
        pipe = build_pipeline().fit(texts, labels)
        path = Path(path or config.MODEL_PATH)
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, path)
        return pipe
