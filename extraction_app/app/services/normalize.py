"""Normalisation : dates ISO, nombres, devises."""
import re
from datetime import date

MONTHS = {
    "janvier": 1, "janv": 1, "fevrier": 2, "février": 2, "fevr": 2, "févr": 2, "mars": 3, "avril": 4, "avr": 4,
    "mai": 5, "juin": 6, "juillet": 7, "juil": 7, "aout": 8, "août": 8, "septembre": 9, "sept": 9,
    "octobre": 10, "oct": 10, "novembre": 11, "nov": 11, "decembre": 12, "décembre": 12, "dec": 12, "déc": 12,
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3, "april": 4, "apr": 4,
    "may": 5, "june": 6, "jun": 6, "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9,
    "october": 10, "november": 11, "december": 12,
}
_MONTH_ALT = "|".join(sorted(MONTHS, key=len, reverse=True))

# Motif de date réutilisable dans les extracteurs (un seul groupe de capture englobant)
DATE_PATTERN = (
    r"(\d{1,2}\s*[/\-.]\s*\d{1,2}\s*[/\-.]\s*\d{2,4}"
    r"|\d{4}-\d{2}-\d{2}"
    rf"|\d{{1,2}}(?:er)?[\s\-]+(?:{_MONTH_ALT})\.?[\s\-,]+\d{{2,4}}"
    rf"|(?:{_MONTH_ALT})\.?\s+\d{{1,2}},?\s+\d{{4}})"
)

_NUM = re.compile(r"^(\d{1,2})\s*[/\-.]\s*(\d{1,2})\s*[/\-.]\s*(\d{2,4})$")
_ISO = re.compile(r"^(\d{4})-(\d{2})-(\d{2})$")
_DMY = re.compile(rf"^(\d{{1,2}})(?:er)?[\s\-]+({_MONTH_ALT})\.?[\s\-,]+(\d{{2,4}})$", re.I)
_MDY = re.compile(rf"^({_MONTH_ALT})\.?\s+(\d{{1,2}}),?\s+(\d{{4}})$", re.I)


def _year(y: str) -> int:
    v = int(y)
    return v if len(y) == 4 else 2000 + v


def _mk(y: int, m: int, d: int):
    try:
        return date(y, m, d).isoformat()
    except ValueError:
        return None


def parse_date(s):
    """Retourne une date ISO (AAAA-MM-JJ) ou None."""
    if not s:
        return None
    s = s.strip().lower()
    if m := _ISO.match(s):
        return _mk(int(m[1]), int(m[2]), int(m[3]))
    if m := _NUM.match(s):
        a, b = int(m[1]), int(m[2])
        iso = _mk(_year(m[3]), b, a)                       # jj/mm/aaaa
        return iso or (_mk(_year(m[3]), a, b) if a <= 12 else None)   # repli mm/jj/aaaa
    if m := _DMY.match(s):
        return _mk(_year(m[3]), MONTHS[m[2].lower()], int(m[1]))
    if m := _MDY.match(s):
        return _mk(int(m[3]), MONTHS[m[1].lower()], int(m[2]))
    return None


# Montants : séparateurs de milliers (espace , .) et 2 décimales obligatoires
MONEY_PATTERN = r"(\d{1,3}(?:[ \u00a0.,]\d{3})*[.,]\d{2}|\d+[.,]\d{2})"
MONEY_RE = re.compile(r"(?<![\d.,])" + MONEY_PATTERN + r"(?![\d])")
# Montants entiers ou décimaux (contrats : « 2 500 euros »)
LOOSE_MONEY = r"(\d{1,3}(?:[ \u00a0.,]\d{3})*(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)"


def parse_amount(s):
    """'1 234,56' | '1,234.56' | 'RM9.00' -> 1234.56 (float) ou None."""
    if s is None:
        return None
    s = re.sub(r"[^\d.,\- ]", "", str(s).replace("\u00a0", " ")).strip().replace(" ", "")
    if not s or not re.search(r"\d", s):
        return None
    if "," in s and "." in s:
        dec = "," if s.rfind(",") > s.rfind(".") else "."
        thou = "." if dec == "," else ","
        s = s.replace(thou, "").replace(dec, ".")
    elif "," in s:
        s = s.replace(",", ".") if re.search(r",\d{1,2}$", s) else s.replace(",", "")
    elif "." in s:
        if re.fullmatch(r"\d{1,3}(\.\d{3}){2,}", s):
            s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


def fmt_amount(v):
    return None if v is None else f"{v:.2f}"


def detect_currency(text):
    t = text or ""
    if re.search(r"€|\beur\b|euros?\b", t, re.I):
        return "EUR"
    if re.search(r"\bdh\b|\bmad\b|dirhams?", t, re.I):
        return "MAD"
    if re.search(r"\brm\s?\d|\bmyr\b|ringgit", t, re.I):
        return "MYR"
    if re.search(r"\$|\busd\b", t, re.I):
        return "USD"
    return None


def plausible_date(iso, lo=1990, hi=2035):
    return bool(iso) and lo <= int(iso[:4]) <= hi
