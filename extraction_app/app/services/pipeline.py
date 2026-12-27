"""Orchestration du traitement : lecture -> prétraitement -> OCR -> classification -> extraction -> validation."""
import time
from dataclasses import dataclass, field

from .. import config, db
from .classifier import DocumentClassifier
from .extractors import get_extractor
from .loader import DocumentLoader
from .models import PageText
from .ocr import OCREngine
from .preprocess import PASS_1, PASS_2, Preprocessor
from .validator import Validator


@dataclass
class PipelineResult:
    pages: list
    doc_type: str
    type_confidence: float
    fields: list
    issues: list = field(default_factory=list)


class Pipeline:
    def __init__(self, classifier=None):
        self.loader, self.pre, self.ocr = DocumentLoader(), Preprocessor(), OCREngine()
        self.classifier = classifier or DocumentClassifier()
        self.validator = Validator()

    # --- étape 1 : obtention du texte (diagramme d'activité 1/2)
    def get_text(self, path, mime):
        pages = []
        for rp in self.loader.load(path, mime, config.MAX_PAGES):
            if self.loader.is_native(rp):
                words = rp.native_words
                pages.append(PageText(rp.index + 1, rp.native_text, words, 100.0, True))
                continue
            res = self.ocr.recognize(self.pre.run(rp.image, PASS_1))
            if res.empty or res.mean_conf < config.OCR_MIN_CONF:          # repli : autre prétraitement
                alt = self.ocr.recognize(self.pre.run(rp.image, PASS_2))
                if not alt.empty and (res.empty or alt.mean_conf > res.mean_conf):
                    res = alt
            pages.append(PageText(rp.index + 1, res.text, res.words, res.mean_conf, False))
        return pages

    # --- étape 2 : analyse du texte (diagramme d'activité 2/2)
    def analyse(self, pages, forced_type=None):
        text = "\n".join(p.text for p in pages)
        words = [w for p in pages[:1] for w in p.words]           # positions : première page
        if forced_type:
            pred_label, pred_conf = forced_type, 1.0
        else:
            pred = self.classifier.predict(text)
            pred_label, pred_conf = pred.label, pred.confidence
        fields = get_extractor(pred_label).extract(text, words)
        issues = self.validator.validate(pred_label, {f.name: f for f in fields})
        return PipelineResult(pages, pred_label, pred_conf, fields, issues)

    def run(self, path, mime, forced_type=None):
        return self.analyse(self.get_text(path, mime), forced_type)

    # --- orchestration avec persistance (classe Pipeline du diagramme de classes)
    def process(self, doc_id, forced_type=None):
        doc = db.get_document(doc_id)
        db.update_document(doc_id, status="processing")
        step = "ocr"
        try:
            t0 = time.perf_counter()
            pages = self.get_text(doc["stored_path"], doc["mime"])
            db.log_event(doc_id, "ocr", (time.perf_counter() - t0) * 1000)
            step, t0 = "extraction", time.perf_counter()
            res = self.analyse(pages, forced_type)
            db.log_event(doc_id, "extraction", (time.perf_counter() - t0) * 1000)
            db.replace_texts(doc_id, pages)
            db.replace_fields(doc_id, res.fields)
            db.update_document(doc_id, status="done", doc_type=res.doc_type, type_confidence=res.type_confidence)
            return res
        except Exception as exc:                                  # on ne journalise que le type d'erreur
            db.log_event(doc_id, step, 0, type(exc).__name__)
            db.update_document(doc_id, status="error")
            raise
