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

# Indices forts : corrigent le modèle quand il répond « autre » alors que le texte est explicite.
STRONG = {
    "facture": [r"\bfacture\b|\binvoice\b", r"\bt\.?t\.?c\b|net [àa] payer|total due|amount due|grand total",
                r"\bh\.?t\b|hors taxes?|sub\s?total", r"\bt\.?v\.?a\b|\bvat\b", r"\bsiret\b|\bsiren\b|\brcs\b|\bice\b",
                r"(?:facture|invoice)\s*(?:n[°ºo]|num|#|no\b)|n[°º]\s*(?:de\s*)?facture", r"[ée]ch[ée]ance|due date|pr[ée]l[èe]vement"],
    "contrat": [r"\b(?:contrat|convention|avenant|bail|agreement)\b", r"\b(?:article|clause)\s+\w+", r"ci-apr[èe]s|hereinafter|soussign",
                r"r[ée]siliation|rupture du contrat|pr[ée]avis|termination", r"les parties|des parties|the parties",
                r"p[ée]riode d.essai|r[ée]mun[ée]ration|loyer|salaire|honoraires|governing law",
                r"employeur|salari[ée]|bailleur|locataire|prestataire|preneur"],
}
STRONG_MIN = {"facture": 5, "contrat": 5}   # calibré sur train + validation


def strong_evidence(text):
    """(type, nombre d'indices) si un type atteint son seuil, sinon None."""
    t = text.lower()
    n = {k: sum(bool(re.search(p, t)) for p in pats) for k, pats in STRONG.items()}
    ok = {k: v - STRONG_MIN[k] for k, v in n.items() if v >= STRONG_MIN[k]}
    if not ok:
        return None
    best = max(ok, key=ok.get)
    return best, n[best]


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
            label = str(self.model.classes_[i])
            # le modèle dit « autre » (ou hésite) mais le vocabulaire est sans ambiguïté
            if (label == "autre" or proba[i] < 0.5) and (ev := strong_evidence(text)):
                return Prediction(ev[0], min(0.8, 0.45 + 0.05 * ev[1]), "rules")
            if proba[i] >= 0.5:
                return Prediction(label, float(proba[i]), "model")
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
