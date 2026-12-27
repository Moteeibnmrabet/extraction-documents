"""Lecture des documents : PDF natif (texte direct) ou image / PDF scanné (rasterisation)."""
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pymupdf
from PIL import Image, ImageSequence

from .models import Word

NATIVE_MIN_CHARS = 40


@dataclass
class RawPage:
    index: int
    image: Optional[np.ndarray]      # BGR, None pour une page native
    native_text: str
    native_words: list


class DocumentLoader:
    def count_pages(self, path, mime):
        if mime == "application/pdf":
            with pymupdf.open(path) as doc:
                return doc.page_count
        if mime == "image/tiff":
            with Image.open(path) as im:
                n = getattr(im, "n_frames", 1)
                im.load()            # lève une exception si illisible
                return n
        self.read_image(path)        # lève ValueError si illisible
        return 1

    @staticmethod
    def read_image(path):
        img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("image illisible")
        return img

    @staticmethod
    def read_tiff(path, max_pages=None):
        """Pages d'un TIFF (éventuellement multipage ou en noir et blanc 1 bit) en BGR."""
        pages = []
        with Image.open(path) as im:
            for i, frame in enumerate(ImageSequence.Iterator(im)):
                if max_pages and i >= max_pages:
                    break
                pages.append(cv2.cvtColor(np.asarray(frame.convert("RGB")), cv2.COLOR_RGB2BGR))
        return pages

    def is_native(self, page: RawPage) -> bool:
        return len(page.native_text.strip()) >= NATIVE_MIN_CHARS

    def load(self, path, mime, max_pages=None):
        if mime == "image/tiff":
            return [RawPage(i, img, "", []) for i, img in enumerate(self.read_tiff(path, max_pages))]
        if mime != "application/pdf":
            return [RawPage(0, self.read_image(path), "", [])]
        pages = []
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc):
                if max_pages and i >= max_pages:
                    break
                text = page.get_text("text")
                if len(text.strip()) >= NATIVE_MIN_CHARS:
                    w, h = page.rect.width, page.rect.height
                    words = [Word(t, 100.0, (x0 / w, y0 / h, x1 / w, y1 / h))
                             for x0, y0, x1, y1, t, *_ in page.get_text("words")]
                    pages.append(RawPage(i, None, text, words))
                else:
                    pix = page.get_pixmap(dpi=220, alpha=False)
                    arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    pages.append(RawPage(i, cv2.cvtColor(arr, cv2.COLOR_RGB2BGR), "", []))
        return pages

    def render_first_page(self, path, mime, width=800):
        """Aperçu PNG de la première page."""
        if mime == "application/pdf":
            with pymupdf.open(path) as doc:
                pix = doc[0].get_pixmap(dpi=110, alpha=False)
                img = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n),
                                   cv2.COLOR_RGB2BGR)
        else:
            img = self.read_tiff(path, 1)[0] if mime == "image/tiff" else self.read_image(path)
        if img.shape[1] > width:
            s = width / img.shape[1]
            img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return cv2.imencode(".png", img)[1].tobytes()
