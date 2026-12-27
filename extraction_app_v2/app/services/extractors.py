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
    def _date(patterns, text, us=False):
        val, conf = FieldExtractor._search(patterns, text)
        iso = parse_date(re.sub(r"\s+", "", val) if val and re.match(r"^\d", val) and "/" in val else val, us) if val else None
        return (iso, conf) if plausible_date(iso) else (None, 0.0)

    @staticmethod
    def _amount(patterns, text):
        val, conf = FieldExtractor._search(patterns, text)
        a = parse_amount(val) if val else None
        return (fmt_amount(a), conf) if a is not None else (None, 0.0)


def _ocr_factor(words):
    confs = [w.conf for w in words] or [100.0]
    return min(1.0, max(0.3, (sum(confs) / len(confs)) / 100 + 0.1))


LEGAL = r"sdn\.?\s*bhd|s\.?a\.?r\.?l|sasu?|s\.a\.?|sa|eurl|gmbh|b\.?v|ltd|limited|llc|inc|plc|corp|cc|ag|co\.?"
LEGAL_RE = re.compile(rf"(?<![\w.])(?:{LEGAL})(?![\w])", re.I)


class InvoiceExtractor(FieldExtractor):
    """Factures françaises et anglaises."""
    fields = ["numero_facture", "date_emission", "date_echeance", "fournisseur", "client",
              "total_ht", "taux_tva", "tva", "total_ttc", "devise"]
    NUM = r"(?=[A-Z0-9\-/_.]*\d)([A-Z0-9][A-Z0-9\-/_.]{2,})"
    PCT = r"(?:\(?\s*\d{1,2}(?:[.,]\d+)?\s*%\s*\)?)?"
    GAP = r"[^\d\n]{0,25}\n?[^\d\n]{0,8}"                     # « Total : 12,00 » ou valeur à la ligne suivante
    HT = (r"(?:total\s*h\.?t\b\.?|montant\s*h\.?t\b\.?|sous[- ]total(?:\s*h\.?t\b\.?)?|total hors taxes?|"
          r"sub[- ]?total|net amount|total net|total excl\w*|amount excl\w*)")
    TVA = r"(?:t\.?v\.?a\.?|\bvat\b|sales tax|\bgst\b|\btax\b)"
    TTC = (r"(?:total\s*t\.?t\.?c\b\.?|net\s*[àa]\s*payer|montant\s*t\.?t\.?c\b\.?|total\s*[àa]\s*payer|grand total|"
           r"total due|amount due|balance due|total payable|amount payable|total incl\w*|invoice total|total amount)")
    HEAD_NOISE = re.compile(r"^(?:page|tel|t[ée]l|fax|vat|tva|siret|ice|date|bill|client|deliver|ship|factur[ée]|www|http|original|"
                            r"duplicat|copy|invoice|facture|num[ée]ro|n°|payment|terms|description|d[ée]signation|article)\b|@|"
                            r"\d{2}[/.-]\d{2}[/.-]\d{2}", re.I)
    ADDRESS = re.compile(r"^\d+[\w,]*\s+\w|\b\d{5}\b|\b(?:rue|avenue|boulevard|street|road|drive|p\.?o\.? box)\b", re.I)

    def _last(self, label, text, conf):
        """Dernière occurrence : les totaux définitifs sont en bas du document."""
        ms = re.findall(label + r"[^\S\n]*[:\-]?" + self.GAP + MONEY_PATTERN, text, re.I)
        a = parse_amount(ms[-1]) if ms else None
        return (a, conf) if a is not None else (None, 0.0)

    def _supplier(self, text):
        v, c = self._search([(r"(?:[ée]metteur|vendeur|fournisseur|prestataire|sold by|seller|vendor)\s*[:\-][ \t]*\n?[ \t]*([^\n]{3,80})", 0.9)], text)
        if v:
            return v, c
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        stop = next((i for i, l in enumerate(lines) if i and re.match(r"bill(?:ed)? to|sold to|client|factur[ée]e? [àa]|destinataire", l, re.I)), 12)
        cands = []
        for i, l in enumerate(lines[:min(stop, 12)]):
            l = re.sub(r"\s*(?:tax invoice|invoice|facture)\s*$", "", l, flags=re.I).strip(" |_-")
            if len(re.findall(r"[A-Za-zÀ-ÿ]", l)) < 3 or self.HEAD_NOISE.search(l):
                continue
            cands.append((3 * bool(LEGAL_RE.search(l)) - 2 * bool(self.ADDRESS.search(l)) - 0.3 * i, -i, l))
        if cands:
            sc, _, l = max(cands)
            return l, 0.8 if sc >= 2 else 0.6
        return None, 0.0

    def extract(self, text, words):
        f = {}
        f["numero_facture"] = self._search([
            (r"(?<!supplier )(?:facture|invoice)\s*(?:n[°ºo]\.?|num[ée]ro|number|no\.?|#|id\b)\s*\.?\s*[:\-]?\s*#?\s*" + self.NUM, 0.95),
            (r"(?:num[ée]ro|n[°º])\s*(?:de\s*)?(?:la\s*)?facture\s*[:\-]?\s*" + self.NUM, 0.95),
            (r"(?:facture|invoice)[ \t]*[:\-]?[ \t]*" + self.NUM, 0.8)], text)
        f["devise"] = (detect_currency(text), 0.9)
        us = f["devise"][0] == "USD"
        f["date_echeance"] = self._date([
            (r"(?:[ée]ch[ée]ance|date limite de paiement|payable (?:avant|jusqu.au)(?:\s+le)?|[àa] (?:payer|r[ée]gler) avant le|"
             r"due\s*date|date\s*due|payment\s*due(?:\s*(?:by|on))?)\s*[:\-]?\s*" + DATE_PATTERN, 0.95)], text, us)
        f["date_emission"] = self._date([
            (r"(?:date\s*(?:d.[ée]mission|de\s*(?:la\s*)?facturation|de\s*(?:la\s*)?facture|of\s*issue)|invoice\s*date|issue\s*date|[ée]mis(?:e)? le|"
             r"(?<!due\s)\bdate)\s*[:\-]?\s*" + DATE_PATTERN, 0.95)], text, us)
        if f["date_emission"][0] is None or f["date_emission"][0] == f["date_echeance"][0]:
            for m in re.finditer(DATE_PATTERN, text, F):
                iso = parse_date(m.group(1), us)
                if plausible_date(iso) and iso != f["date_echeance"][0]:
                    f["date_emission"] = (iso, 0.6)
                    break
        ht, tva = self._last(self.HT, text, 0.95), self._last(self.TVA + r"[^\d\n%]{0,12}" + self.PCT, text, 0.9)
        ttc = self._last(self.TTC, text, 0.95)
        if ttc[0] is None:                                         # ligne « TOTAL » seule
            ttc = self._last(r"(?:^|\n)[ \t]*total\b(?!\s*(?:h\.?t|hors|excl|t\.?v\.?a|vat|tax|qty|net))", text, 0.85)
        known = [x[0] for x in (ht, tva, ttc)]
        if known.count(None) == 1:                                 # déduit : confiance basse -> signalé à vérifier
            if known[0] is None and ttc[0] >= tva[0]:
                ht = (ttc[0] - tva[0], 0.5)
            elif known[2] is None:
                ttc = (ht[0] + tva[0], 0.5)
        for k, (v, c) in (("total_ht", ht), ("tva", tva), ("total_ttc", ttc)):
            f[k] = (fmt_amount(v), c)
        t, c = self._search([(self.TVA + r"[^\d\n%]{0,12}\(?\s*(\d{1,2}(?:[.,]\d+)?)\s*%", 0.9)], text)
        f["taux_tva"] = (t.replace(",", ".") if t else None, c)
        f["client"] = self._search([
            (r"(?:factur[ée]e?\s*[àa]|client|destinataire|bill(?:ed)?\s*to|sold\s*to)\s*[:\-]?[ \t]*\n?[ \t]*(?:deliver to|ship to)?[ \t]*\n?[ \t]*([^\n]{3,80})", 0.85)], text)
        f["fournisseur"] = self._supplier(text)
        if f["fournisseur"][0] is None and (nlp := get_nlp()):
            orgs = [e.text for e in nlp(text[:600]).ents if e.label_ == "ORG"]
            if orgs:
                f["fournisseur"] = (orgs[0], 0.5)
        return self._build(f, words, _ocr_factor(words))


class ReceiptExtractor(FieldExtractor):
    fields = ["company", "date", "address", "total", "devise"]
    COMPANY_HINT = re.compile(r"\b(enterprise|trading|restaurant|restoran|resto|shop|store|mart|market|hardware|company|bakery|bakeries|"
                              r"supplies|supply|house|supermarch[ée]|boulangerie|pharmacie|librairie|caf[ée]|hypermarket|stationery|"
                              r"march[ée]|bazar|[ée]picerie|carrefour)\b", re.I)
    # « SDN BHD » et ses lectures OCR fréquentes (SON BHD, SDN BILD, SDN EHD...)
    SDN = re.compile(r"\b[s5][do0][nk]\.?\s*[be][hinl]{1,2}[do]\b|\bs/b\b|\bs\.?a\.?r\.?l\b|\bsas\b|\bsa\b|\bltd\b|\bb[hn][do]\b", re.I)
    NOISE = re.compile(r"tax inv|company no|receipt|ticket|duplicata|facture|cash\s*(?:bill|sales)|invoice|simplified|re[çc]u|"
                       r"\bgst\b|\btel\b|\bfax\b|www|@|welcome|thank|\btq\b|shopping with|owned by|counter|cashier|bienvenue|merci|^\W*$", re.I)
    ADDRESS = re.compile(r"\b(jalan|jln|lot|no\.?\s*\d|rue|avenue|av\.|bd|boulevard|taman|lorong|lebuh\w*|seksyen|bandar|selangor|"
                         r"kuala|johor|level|floor|\d{5})\b", re.I)
    SKIP_TOTAL = re.compile(r"qty|qly|gly|quantity|\bitems?\b|excl|saving|discount|remise|includes|included|summary|"
                            r"(?:gst|tax|tva)\s*pa[yv]|\bsupp[il]+es\b(?!.*inc.*payable)|"
                            r"(?:total|tax)\s*(?:gst|tax|tva)\b(?!.*incl)|sans taxe|\bht\b", re.I)
    TOTAL = re.compile(r"\bt[o0][tl][ao][li!1]\b|total|\bpayable\b|amount (?:due|paid|to be paid)|paid amount|[àa] payer|after round", re.I)
    FINAL = re.compile(r"grand|rounded|after\s*(?:round|adj)|amount due|payable|to be paid|paid|[àa] payer|\bnett?\b", re.I)
    INCL = re.compile(r"inc|ttc|payable", re.I)

    def _company(self, lines):
        def score(i, l):
            core = re.sub(r"\([^)]*\d[^)]*\)?", "", l)                # n° d'immatriculation « (126926-H) »
            letters = re.findall(r"[A-Za-zÀ-ÿ]", core)
            if len(letters) < 3 or self.NOISE.search(core):
                return -9
            sc = 6 * bool(self.SDN.search(core)) + 3 * bool(self.COMPANY_HINT.search(core))
            sc += 2 * (sum(ch.isupper() for ch in letters) / len(letters) > 0.7) + (6 <= len(core) <= 55)
            sc -= 3 * (len(letters) / max(1, len(re.sub(r"\s", "", core))) < 0.7)
            sc -= 4 * bool(self.ADDRESS.search(core)) + 3 * (len(re.findall(r"\d", core)) >= 4)
            ws = re.findall(r"[A-Za-zÀ-ÿ]+", core)
            sc -= 2 * (sum(len(w) <= 2 for w in ws) > len(ws) / 2)      # bruit OCR : surtout des bribes
            return sc - 0.35 * i
        scored = [(score(i, l), -i, l) for i, l in enumerate(lines[:10])]
        sc, _, l = max(scored, default=(-9, 0, None))
        if sc <= -6:
            return None, 0.0
        l = re.sub(r"\s*\((?=[^)]*\d{3})[^)]*\)?\s*$", "", l).strip(" .,:;|~_-")
        return l, 0.85 if sc >= 4 else 0.5

    def _receipt_date(self, text):
        best = None
        for m in re.finditer(DATE_PATTERN, text, F):
            raw = re.sub(r"\s+", "", m.group(1)) if "/" in m.group(1) else m.group(1)
            iso = parse_date(raw)
            if not plausible_date(iso):
                continue
            ctx_b, ctx_a = text[max(0, m.start() - 18):m.start()], text[m.end():m.end() + 12]
            sc = 3 * bool(re.search(r"dat[eo]|\ble\s*$", ctx_b, re.I)) + 2 * bool(re.match(r"\s*\S{0,3}\s*\d{1,2}\s*[:.]\s*\d{2}", ctx_a))
            sc += 2 * bool(re.search(r"\d{4}", raw)) - 2 * bool(re.search(r"\d\.\d", raw)) + bool("/" in raw)
            if best is None or sc > best[0]:
                best = (sc, iso)
        return (best[1], 0.95 if best[0] >= 5 else 0.75 if best[0] >= 2 else 0.5) if best else (None, 0.0)

    def extract(self, text, words):
        lines = [l.strip() for l in text.split("\n") if l.strip()]
        f = {"company": self._company(lines), "date": self._receipt_date(text), "total": self._total(lines),
             "devise": (detect_currency(text), 0.8)}
        addr = []                                                  # bloc de lignes consécutives, en haut du reçu
        for l in lines[:10]:
            if self.ADDRESS.search(l) and not self.NOISE.search(l) and not MONEY_RE.search(l):
                addr.append(l)
            elif addr:
                break
        f["address"] = (", ".join(addr[:3]), 0.5) if addr else (None, 0.0)
        return self._build(f, words, _ocr_factor(words))

    @staticmethod
    def _amounts(l):
        return [a for m in MONEY_RE.findall(l) if (a := parse_amount(m)) is not None]

    def _total(self, lines):
        # « 73. 00 » et « RM10. 45 » -> décimales recollées
        lines = [re.sub(r"(\d)\s*[.,]\s+(\d{2})\b(?!\s*[.,/:]\d)", r"\1.\2", l) for l in lines]
        stop = next((i for i, l in enumerate(lines) if i > 3 and re.search(r"summa|r[ée]capitulatif|sum+ary", l, re.I)), len(lines))
        cash = change = None; rounding = None; cands = {}
        seen = {}
        for i, l in enumerate(lines):
            am = self._amounts(l)
            for x in am:
                seen[x] = seen.get(x, 0) + 1
            if i >= stop:
                continue
            if re.search(r"round", l, re.I) and not re.search(r"total|after", l, re.I):
                if am and am[-1] < 0.1:
                    rounding = -am[-1] if re.search(r"-\s*(?:RM\s*)?0", l) else am[-1]
                continue
            if re.search(r"change|rendu|monnaie", l, re.I):
                if am:
                    change = am[-1]
                continue
            if re.search(r"^\W*(?:cash|esp[èe]ces|tender|paid|payment|visa|master|card|carte)|cash (?:received|tender)|tendered", l, re.I) and not self.TOTAL.search(l):
                if am:
                    cash = am[-1]
                continue
            if not self.TOTAL.search(l) or self.SKIP_TOTAL.search(l):
                continue
            nxt = not am and i + 1 < stop and not re.search(r"[A-Za-z]{4}", lines[i + 1])
            am = am or (self._amounts(lines[i + 1]) if nxt else [])
            if not am or am[-1] == 0:
                continue
            sub = bool(re.search(r"sub|sous", l, re.I))
            w = 2 + 2.5 * bool(self.FINAL.search(l)) + 1 * bool(self.INCL.search(l)) - 1.5 * sub - 0.5 * nxt + 0.01 * i
            if not cands.get(am[-1]) or cands[am[-1]] < w:
                cands[am[-1]] = w
        paid = round(cash - change, 2) if cash is not None and change is not None and cash > change else None
        for x in list(cands):
            if rounding and (y := round(x + rounding, 2)) in seen and y != x:    # total arrondi imprimé ailleurs
                cands[y] = max(cands.get(y, 0), cands[x] + 1)
        for x in cands:
            cands[x] += min(2, seen.get(x, 0) - 1) * 0.5
            if paid is not None and abs(x - paid) < 0.005:                       # espèces - rendu = total
                cands[x] += 4
            elif change == 0 and cash is not None and abs(x - cash) < 0.005:
                cands[x] += 2
        if cands:
            best = max(cands, key=cands.get)
            # le calcul espèces - rendu tranche quand il tombe à quelques centimes ou chiffres près (erreur OCR)
            if paid and best != paid and paid in seen and cands[best] < 4:
                return fmt_amount(paid), 0.7
            return fmt_amount(best), 0.95 if cands[best] >= 6 else 0.85 if cands[best] >= 4 else 0.6
        if paid:
            return fmt_amount(paid), 0.6
        # repli : montant le plus grand répété, sinon le plus grand, hors somme remise
        allm = {a: n for a, n in seen.items() if a and a != cash} or {a: n for a, n in seen.items() if a}
        if not allm:
            return None, 0.0
        rep = [a for a, n in allm.items() if n >= 2]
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
