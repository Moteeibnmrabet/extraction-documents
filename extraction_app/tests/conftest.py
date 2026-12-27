import io
import shutil

import cv2
import numpy as np
import pymupdf
import pytest
from fastapi.testclient import TestClient
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from app import config
from app.main import app

HEADERS = {"X-API-Key": config.API_KEY}
HAS_TESSERACT = shutil.which("tesseract") is not None

INVOICE_LINES = ["Atlas Informatique SARL", "12 rue des Lilas, 75011 Paris", "FACTURE N° FA-2026-0123",
                 "Date d'émission : 12 mars 2026", "Date d'échéance : 11/04/2026", "Facturé à :", "Nova Conseil SAS",
                 "Total HT : 1 000,00 €", "TVA (20 %) : 200,00 €", "Total TTC : 1 200,00 €"]


def make_pdf(lines, pages=1):
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    for _ in range(pages):
        y = 780
        for l in lines:
            c.setFont("Helvetica", 12); c.drawString(60, y, l); y -= 22
        c.showPage()
    c.save()
    return buf.getvalue()


@pytest.fixture(autouse=True)
def isolated_storage(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(config, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "app.db")


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def invoice_pdf():
    return make_pdf(INVOICE_LINES)


@pytest.fixture
def invoice_png():
    """Facture rendue en image légèrement tournée, pour tester le chemin OCR."""
    with pymupdf.open(stream=make_pdf(INVOICE_LINES), filetype="pdf") as d:
        pix = d[0].get_pixmap(dpi=200, alpha=False)
    img = cv2.cvtColor(np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, 3), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    img = cv2.warpAffine(img, cv2.getRotationMatrix2D((w / 2, h / 2), 1.5, 1), (w, h), borderValue=(255, 255, 255))
    return cv2.imencode(".png", img)[1].tobytes()


def upload(client, content, name="doc.pdf", ctype="application/pdf"):
    return client.post("/api/v1/documents/upload", headers=HEADERS, files={"file": (name, content, ctype)})
