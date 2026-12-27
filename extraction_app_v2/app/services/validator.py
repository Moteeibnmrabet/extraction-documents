"""Validation des champs : formats, plausibilité, cohérence HT + TVA = TTC."""
from datetime import date

from .models import FieldResult, Issue
from .normalize import parse_date

REQUIRED = {
    "facture": ["numero_facture", "date_emission", "fournisseur", "total_ttc"],
    "recu": ["company", "date", "total"],
    "contrat": ["type_contrat", "partie_1", "partie_2"],
    "autre": [],
}
DATE_FIELDS = {"date_emission", "date_echeance", "date", "date_signature"}
AMOUNT_FIELDS = {"total_ht", "tva", "total_ttc", "total", "montant"}
LOW_CONF = 0.6


def _f(fields, name):
    fr = fields.get(name)
    return float(fr.value) if fr is not None and fr.value not in (None, "") else None


class Validator:
    def validate(self, doc_type, fields):
        """fields : dict nom -> FieldResult (valeurs finales). Met à jour .validation et renvoie les Issue."""
        issues = []

        def flag(name, level, msg):
            issues.append(Issue(name, level, msg))
            if name in fields and fields[name].validation != "missing":
                fields[name].validation = "warning" if level == "warning" else "error"

        for fr in fields.values():
            fr.validation = "ok"
        for name in REQUIRED.get(doc_type, []):
            fr = fields.get(name)
            if fr is None or fr.value in (None, ""):
                issues.append(Issue(name, "warning", "Champ obligatoire non trouvé"))
                if fr is not None:
                    fr.validation = "missing"

        for name, fr in fields.items():
            if fr.value in (None, ""):
                continue
            if name in DATE_FIELDS:
                iso = parse_date(fr.value)
                if iso is None:
                    flag(name, "error", "Format de date invalide (attendu AAAA-MM-JJ)")
                elif not (1990 <= int(iso[:4]) <= date.today().year + 1):
                    flag(name, "warning", "Date peu plausible")
            if name in AMOUNT_FIELDS:
                try:
                    if float(fr.value) < 0:
                        flag(name, "error", "Montant négatif")
                except ValueError:
                    flag(name, "error", "Montant invalide")
            if fr.confidence < LOW_CONF and fr.validation == "ok":
                flag(name, "warning", f"Confiance faible ({fr.confidence:.0%}) : à vérifier")

        if doc_type == "facture":
            try:
                ht, tva, ttc = _f(fields, "total_ht"), _f(fields, "tva"), _f(fields, "total_ttc")
                if None not in (ht, tva, ttc) and abs(ht + tva - ttc) > 0.02:
                    flag("total_ttc", "warning", f"Incohérence : HT {ht:.2f} + TVA {tva:.2f} ≠ TTC {ttc:.2f}")
                taux = _f(fields, "taux_tva")
                if None not in (ht, tva, taux) and abs(ht * taux / 100 - tva) > 0.05:
                    flag("tva", "warning", f"TVA incohérente avec le taux de {taux:g} %")
                d1, d2 = fields.get("date_emission"), fields.get("date_echeance")
                if d1 and d2 and d1.value and d2.value:
                    a, b = parse_date(d1.value), parse_date(d2.value)
                    if a and b and b < a:
                        flag("date_echeance", "warning", "Échéance antérieure à la date d'émission")
            except ValueError:
                pass
        return issues
