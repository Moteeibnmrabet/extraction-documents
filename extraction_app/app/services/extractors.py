"""Extracteurs de champs par type de document (regex, mots-clés ancres, spaCy en appoint).

FieldExtractor est l'interface ; ajouter un type de document = ajouter une classe et l'enregistrer dans EXTRACTORS.
"""
import re
from abc import ABC, abstractmethod

from .models import FieldResult
from .normalize import (DATE_PATTERN, LOOSE_MONEY, MONEY_PATTERN, MONEY_RE, detect_currency, fmt_amount,
                        parse_amount, parse_date, plausible_date)

F = re.IGNORECASE | re.DOTALL
_nlp = None
_nlp_tried = False


def get_nlp():
    """Modèle spaCy français si disponible (appoint optionnel), sinon None."""
    global _nlp, _nlp_tried
    if not _nlp_tried:
        _nlp_tried = True
        try:
            import spacy
            _nlp = spacy.load("fr_core_news_sm", disable=["parser", "lemmatizer"])
        except Exception:
            _nlp = None
    return _nlp


def _norm_tok(s):
    return re.sub(r"[^\w]", "", s.lower())


def locate(value, words):
    """Boîte englobante (relative) des mots de l'OCR/PDF correspondant à la valeur, ou None."""
    if not value or not words:
        return None
    toks = [_norm_tok(t) for t in str(value).split() if _norm_tok(t)]
    if not toks:
        return None
    wn = [_norm_tok(w.text) for w in words]
    for i in range(len(words) - len(toks) + 1):
        if wn[i:i + len(toks)] == toks:
            seg = words[i:i + len(toks)]
            return [round(min(w.bbox[0] for w in seg), 4), round(min(w.bbox[1] for w in seg), 4),
                    round(max(w.bbox[2] for w in seg), 4), round(max(w.bbox[3] for w in seg), 4)]
    for t in sorted(toks, key=len, reverse=True)[:1]:
        for w, n in zip(words, wn):
            if n == t:
                return [round(c, 4) for c in w.bbox]
    return None


class FieldExtractor(ABC):
    fields: list = []

    @abstractmethod
    def extract(self, text, words):
        """Retourne la liste des FieldResult (un par champ du schéma, valeur None si introuvable)."""

    # --- utilitaires communs
    def _build(self, found, words, ocr_conf):
        """found: nom -> (valeur, confiance_règle). Applique la confiance OCR et la localisation."""
        out = []
        for name in self.fields:
            val, rc = found.get(name, (None, 0.0))
            if val in (None, ""):
                out.append(FieldResult(name, None, 0.0, None, "missing"))
            else:
                bb = locate(val, words) if name not in ("type_contrat",) else None
                out.append(FieldResult(name, str(val), round(rc * ocr_conf, 3), bb))
        return out

    @staticmethod
    def _search(patterns, text, group=1):
        for pat, conf in patterns:
            m = re.search(pat, text, F)
            if m:
                return m.group(group).strip(), conf
        return None, 0.0

    @staticmethod
    def _date(patterns, text):
        val, conf = FieldExtractor._search(patterns, text)
        iso = parse_date(re.sub(r"\s+", "", val) if val and re.match(r"^\d", val) and "/" in val else val) if val else None
        return (iso, conf) if plausible_date(iso) else (None, 0.0)

    @staticmethod
    def _amount(patterns, text):
        val, conf = FieldExtractor._search(patterns, text)
        a = parse_amount(val) if val else None
        return (fmt_amount(a), conf) if a is not None else (None, 0.0)


def _ocr_factor(words):
    confs = [w.conf for w in words] or [100.0]
    return min(1.0, max(0.3, (sum(confs) / len(confs)) / 100 + 0.1))


class InvoiceExtractor(FieldExtractor):
    fields = ["numero_facture", "date_emission", "date_echeance", "fournisseur", "client",
              "total_ht", "taux_tva", "tva", "total_ttc", "devise"]

    def extract(self, text, words):
        f = {}
        f["numero_facture"] = self._search([
            (r"(?:facture|invoice)\s*(?:n[°ºo]\.?|num[ée]ro|no\.?|#)?\s*[:\-]?\s*(?=[A-Z0-9\-/_.]*\d)([A-Z0-9][A-Z0-9\-/_.]{2,})", 0.95)], text)
        f["date_echeance"] = self._date([
            (r"(?:[ée]ch[ée]ance|date limite de paiement|payable (?:avant|jusqu.au)(?:\s+le)?|[àa] payer avant le)\s*[:\-]?\s*" + DATE_PATTERN, 0.95)], text)
        f["date_emission"] = self._date([
            (r"(?:date\s*(?:d.[ée]mission|de\s*facturation|de\s*facture)|[ée]mis(?:e)? le|date)\s*[:\-]?\s*" + DATE_PATTERN, 0.95)], text)
        if f["date_emission"][0] is None or f["date_emission"][0] == f["date_echeance"][0]:
            for m in re.finditer(DATE_PATTERN, text, F):
                iso = parse_date(m.group(1))
                if plausible_date(iso) and iso != f["date_echeance"][0]:
                    f["date_emission"] = (iso, 0.6)
                    break
        f["total_ht"] = self._amount([
            (r"(?:total\s*h\.?t\.?|montant\s*h\.?t\.?|sous[- ]total\s*h\.?t\.?|total hors taxes?)[^\d]{0,25}" + MONEY_PATTERN, 0.95)], text)
        f["tva"] = self._amount([
            (r"(?:montant\s*)?t\.?v\.?a\.?(?:\s*\(?\s*\d{1,2}(?:[.,]\d+)?\s*%\s*\)?)?\s*[:\-]?\s*" + MONEY_PATTERN, 0.9)], text)
        f["total_ttc"] = self._amount([
            (r"(?:total\s*t\.?t\.?c\.?|net\s*[àa]\s*payer|montant\s*t\.?t\.?c\.?|total\s*[àa]\s*payer)[^\d]{0,25}" + MONEY_PATTERN, 0.95)], text)
        t, c = self._search([(r"t\.?v\.?a\.?\s*\(?\s*(\d{1,2}(?:[.,]\d+)?)\s*%", 0.9)], text)
        f["taux_tva"] = (t.replace(",", ".") if t else None, c)
        f["devise"] = (detect_currency(text), 0.9)
        f["client"] = self._search([
            (r"(?:factur[ée]e?\s*[àa]|client|destinataire)\s*[:\-]?[ \t]*\n?[ \t]*([^\n]{3,80})", 0.85)], text)
        f["fournisseur"] = self._search([
            (r"(?:[ée]metteur|vendeur|fournisseur|prestataire)\s*[:\-]?[ \t]*\n?[ \t]*([^\n]{3,80})", 0.9)], text)
        if f["fournisseur"][0] is None:
            for line in [l.strip() for l in text.split("\n")[:8]]:
                if len(re.findall(r"[A-Za-zÀ-ÿ]", line)) >= 3 and not re.search(
                        r"facture|invoice|\d{2}[/.-]\d{2}", line, re.I):
                    f["fournisseur"] = (line, 0.6)
                    break
        if f["fournisseur"][0] is None and (nlp := get_nlp()):
            orgs = [e.text for e in nlp(text[:600]).ents if e.label_ == "ORG"]
            if orgs:
                f["fournisseur"] = (orgs[0], 0.5)
        return self._build(f, words, _ocr_factor(words))


class ReceiptExtractor(FieldExtractor):
    fields = ["company", "date", "address", "total", "devise"]
    COMPANY_HINT = re.compile(r"\b(sdn|bhd|enterprise|trading|restaurant|resto|shop|store|mart|market|hardware|"
                              r"s\.?a\.?r\.?l|sas|sa|supermarch[ée]|boulangerie|pharmacie|caf[ée]|cafe|"
                              r"hypermarket|stationery|trading|marche|march[ée]|bazar|epicerie|[ée]picerie)\b", re.I)
    NOISE = re.compile(r"tax invoice|receipt|ticket|duplicata|facture|cash bill|invoice|simplified|re[çc]u|"
                       r"gst|tel|fax|www|^\W*$", re.I)
    SKIP_TOTAL = re.compile(r"sub\s*-?\s*total|qty|quantity|item|excl|saving|discount|remise|rounding adj", re.I)
    TAX_WORD = re.compile(r"gst|tax|tva", re.I)
    INCL = re.compile(r"incl|clusive|ttc", re.I)
    PRIO2 = re.compile(r"grand|round|amount due|net [àa] payer|[àa] payer|incl|ttc|inclusive|amt", re.I)

    def extract(self, text, words):
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        f = {}
        # société : meilleure ligne d'en-tête selon un score (suffixe juridique, majuscules, propreté OCR)
        def score(l):
            letters = re.findall(r"[A-Za-zÀ-ÿ]", l)
            if len(letters) < 3 or self.NOISE.search(l):
                return -9
            nonsp = len(re.sub(r"\s", "", l))
            sc = 3 * bool(self.COMPANY_HINT.search(l))
            sc += 2 * (sum(ch.isupper() for ch in letters) / len(letters) > 0.7)
            sc += 1 * (6 <= len(l) <= 55)
            sc -= 3 * (len(letters) / max(1, nonsp) < 0.7)
            sc -= 3 * (len(re.findall(r"\d", l)) >= 4)          # ligne d'adresse / n° d'immatriculation
            return sc
        scored = [(score(l), -i, l) for i, l in enumerate(lines[:8])]
        best = max(scored, default=(-9, 0, None))
        f["company"] = (best[2], 0.85 if best[0] >= 4 else 0.55) if best[0] > -9 else (None, 0.0)
        # date
        d, c = self._date([(r"date[^\d\n]{0,12}" + DATE_PATTERN, 0.95)], text)
        if d is None:
            for m in re.finditer(DATE_PATTERN, text, F):
                iso = parse_date(m.group(1))
                if plausible_date(iso):
                    d, c = iso, 0.7
                    break
        f["date"] = (d, c)
        # total
        f["total"] = self._total(lines)
        f["devise"] = (detect_currency(text), 0.8)
        # adresse
        addr = []
        for l in lines[:10]:
            if re.search(r"\b(jalan|jln|lot|no\.?\s*\d|rue|avenue|av\.|bd|boulevard|taman|lorong|\d{5})\b", l, re.I) \
                    and not self.NOISE.search(l):
                addr.append(l)
        f["address"] = (", ".join(addr[:3]), 0.5) if addr else (None, 0.0)
        return self._build(f, words, _ocr_factor(words))

    def _total(self, lines):
        lines = [re.sub(r"(\d)\s*[.,]\s+(\d{2})\b", r"\1.\2", l) for l in lines]   # « 73. 00 » -> « 73.00 »
        stop = next((i for i, l in enumerate(lines) if re.search(r"summary|r[ée]capitulatif", l, re.I)), len(lines))
        best = None                                    # (priorité, rang, valeur)
        for i, l in enumerate(lines[:stop]):
            if not re.search(r"total", l, re.I) or self.SKIP_TOTAL.search(l):
                continue
            if self.TAX_WORD.search(l) and not self.INCL.search(l):
                continue
            ms = MONEY_RE.findall(l)
            if not ms and i + 1 < len(lines):
                ms = MONEY_RE.findall(lines[i + 1])
            if not ms:
                continue
            amount = parse_amount(ms[-1])
            prio = 2 if self.PRIO2.search(l) else 1
            if best is None or (prio, i) >= (best[0], best[1]):
                best = (prio, i, amount)
        if best:
            return fmt_amount(best[2]), 0.9 if best[0] == 2 else 0.8
        # repli : montant le plus grand parmi ceux qui apparaissent au moins deux fois (total, espèces, résumé...)
        allm = [parse_amount(m) for l in lines for m in MONEY_RE.findall(l)]
        allm = [a for a in allm if a is not None]
        if not allm:
            return None, 0.0
        from collections import Counter
        cnt = Counter(allm)
        rep = [a for a, n in cnt.items() if n >= 2]
        return fmt_amount(max(rep) if rep else max(allm)), 0.45 if rep else 0.35


class ContractExtractor(FieldExtractor):
    fields = ["type_contrat", "partie_1", "partie_2", "date_signature", "montant", "devise", "duree"]
    TYPES = [(r"contrat de travail|\bcdi\b|\bcdd\b", "travail"), (r"\bbail\b|contrat de location", "bail"),
             (r"prestations? de services?", "prestation"), (r"contrat de vente|\bvente\b", "vente")]

    def extract(self, text, words):
        f = {}
        head = "\n".join(text.split("\n")[:12])
        for pat, label in self.TYPES:
            if re.search(pat, head, re.I):
                f["type_contrat"] = (label, 0.9)
                break
        else:
            for pat, label in self.TYPES:
                if re.search(pat, text, re.I):
                    f["type_contrat"] = (label, 0.6)
                    break
        f["partie_1"] = self._search([(r"d.une part,?\s*(.+?)(?:,|\s+ci-apr[èe]s)", 0.9),
                                      (r"entre\s*:?\s*(.+?)\s*(?:,|\bet\b)", 0.6)], text)
        f["partie_2"] = self._search([(r"et d.autre part,?\s*(.+?)(?:,|\s+ci-apr[èe]s)", 0.9),
                                      (r"\bet\s+(?:M\.|Mme|Monsieur|Madame|la soci[ée]t[ée])\s*(.+?)(?:,|\s+ci-apr)", 0.5)], text)
        if (f["partie_1"][0] is None or f["partie_2"][0] is None) and (nlp := get_nlp()):
            ents = [e.text for e in nlp(text[:1500]).ents if e.label_ in ("ORG", "PER")]
            if f["partie_1"][0] is None and ents:
                f["partie_1"] = (ents[0], 0.45)
            if f["partie_2"][0] is None and len(ents) > 1:
                f["partie_2"] = (ents[1], 0.45)
        for k in ("partie_1", "partie_2"):
            v, c = f[k]
            if v:
                v = re.sub(r"\s+", " ", re.sub(r"^(?:la\s+soci[ée]t[ée]|l.entreprise|monsieur|madame|mme|m\.)\s+", "", v.strip(), flags=re.I))
                f[k] = (v, c)
        f["date_signature"] = self._date([
            (r"fait\s*[àa]\s*[^\n,]{2,40},?\s*le\s*" + DATE_PATTERN, 0.95),
            (r"sign[ée]\s*le\s*" + DATE_PATTERN, 0.8)], text)
        m = re.search(r"(?:salaire|r[ée]mun[ée]ration|loyer|prix|montant|honoraires)[^\d]{0,70}?" + LOOSE_MONEY +
                      r"\s*(€|euros?|eur\b|dh\b|mad\b|dirhams?)", text, F)
        if m and parse_amount(m.group(1)) is not None:
            f["montant"] = (fmt_amount(parse_amount(m.group(1))), 0.9)
            f["devise"] = (detect_currency(m.group(2)), 0.9)
        d, c = self._search([(r"dur[ée]e\s*(?:de|:)?\s*(\d+\s*(?:mois|ans?|semaines?|jours?))", 0.9),
                             (r"(dur[ée]e ind[ée]termin[ée]e)", 0.9)], text)
        f["duree"] = (d.lower() if d else None, c)
        return self._build(f, words, _ocr_factor(words))


class GenericExtractor(FieldExtractor):
    fields = ["titre", "objet", "date", "email", "telephone"]

    def extract(self, text, words):
        f = {}
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        if lines:
            f["titre"] = (lines[0][:120], 0.5)
        f["objet"] = self._search([(r"objet\s*:\s*([^\n]{3,150})", 0.9)], text)
        for m in re.finditer(DATE_PATTERN, text, F):
            iso = parse_date(m.group(1))
            if plausible_date(iso):
                f["date"] = (iso, 0.7)
                break
        f["email"] = self._search([(r"([\w.+-]+@[\w-]+\.[\w.-]+)", 0.95)], text)
        f["telephone"] = self._search([(r"((?:\+\d{2,3}|0)[\s.]?\d(?:[\s.]?\d{2}){4})", 0.8)], text)
        return self._build(f, words, _ocr_factor(words))


EXTRACTORS = {"facture": InvoiceExtractor, "recu": ReceiptExtractor,
              "contrat": ContractExtractor, "autre": GenericExtractor}


def get_extractor(doc_type):
    return EXTRACTORS.get(doc_type, GenericExtractor)()
