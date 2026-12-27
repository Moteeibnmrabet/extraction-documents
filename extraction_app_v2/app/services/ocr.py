"""OCR Tesseract : texte reconstruit ligne par ligne, mots avec confiance et position."""
import os
from dataclasses import dataclass, field

import pytesseract
from pytesseract import Output

from .. import config
from .models import Word

if os.getenv("TESSERACT_CMD"):
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]


@dataclass
class OCRResult:
    text: str = ""
    words: list = field(default_factory=list)
    mean_conf: float = 0.0

    @property
    def empty(self):
        return len(self.words) == 0


class OCREngine:
    def recognize(self, img, lang=None, psm=6):
        lang = lang or config.OCR_LANG
        data = pytesseract.image_to_data(img, lang=lang, config=f"--oem 1 --psm {psm}",
                                         output_type=Output.DICT)
        H, W = img.shape[:2]
        lines, words, confs = {}, [], []
        for i, raw in enumerate(data["text"]):
            t = (raw or "").strip()
            try:
                c = float(data["conf"][i])
            except (TypeError, ValueError):
                c = -1.0
            if not t or c < 0:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            words.append(Word(t, c, (x / W, y / H, (x + w) / W, (y + h) / H)))
            confs.append(c)
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append(t)
        text = "\n".join(" ".join(v) for _, v in sorted(lines.items()))
        return OCRResult(text, words, sum(confs) / len(confs) if confs else 0.0)
