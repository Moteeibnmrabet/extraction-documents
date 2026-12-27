"""Structures de données partagées par le pipeline."""
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Word:
    text: str
    conf: float                      # 0-100 (100 pour un PDF natif)
    bbox: tuple                      # (x0, y0, x1, y1) relatifs à la page, entre 0 et 1


@dataclass
class PageText:
    page: int
    text: str
    words: list
    mean_conf: float
    native: bool


@dataclass
class FieldResult:
    name: str
    value: Optional[str]
    confidence: float = 0.0
    bbox: Optional[list] = None
    validation: str = "ok"           # ok | warning | missing


@dataclass
class Issue:
    field: str
    level: str                       # warning | error
    message: str


@dataclass
class Prediction:
    label: str
    confidence: float
    source: str                      # model | rules
