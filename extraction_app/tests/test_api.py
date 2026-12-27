import io

import pytest
from openpyxl import load_workbook

from app import config
from .conftest import HAS_TESSERACT, HEADERS, INVOICE_LINES, make_pdf, upload


def extract(client, doc_id, **kw):
    return client.post(f"/api/v1/documents/{doc_id}/extract", headers=HEADERS, **kw)


def field(result, name):
    return next(f for f in result["fields"] if f["name"] == name)


# ---------------------------------------------------------------- sécurité
def test_health_sans_cle(client):
    body = client.get("/api/v1/health").json()
    assert body["status"] == "ok" and "ocr" in body and "modele_classification" in body


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "mauvaise-cle"}])
def test_cle_api_requise(client, invoice_pdf, headers):
    r = client.post("/api/v1/documents/upload", headers=headers,
                    files={"file": ("a.pdf", invoice_pdf, "application/pdf")})
    assert r.status_code == 401


# ---------------------------------------------------------------- upload
def test_upload_valide(client, invoice_pdf):
    r = upload(client, invoice_pdf)
    assert r.status_code == 201
    body = r.json()
    assert body["pages"] == 1 and body["mime"] == "application/pdf" and body["status"] == "uploaded"
    assert client.get(body["preview_url"], headers=HEADERS).headers["content-type"] == "image/png"


def test_upload_format_non_supporte_415(client):
    assert upload(client, b"juste du texte", "a.txt", "text/plain").status_code == 415


def test_upload_extension_trompeuse_415(client):
    assert upload(client, b"MZ\x90\x00 executable", "facture.pdf").status_code == 415


def test_upload_vide_422(client):
    assert upload(client, b"").status_code == 422


def test_upload_trop_volumineux_413(client, invoice_pdf, monkeypatch):
    monkeypatch.setattr(config, "MAX_SIZE_BYTES", 500)
    assert upload(client, invoice_pdf).status_code == 413


def test_upload_trop_de_pages_422(client, monkeypatch):
    monkeypatch.setattr(config, "MAX_PAGES", 2)
    assert upload(client, make_pdf(INVOICE_LINES, pages=3)).status_code == 422


def test_upload_pdf_corrompu_422(client):
    assert upload(client, b"%PDF-1.4 ceci n'est pas un vrai pdf").status_code == 422


def test_nom_de_fichier_assaini(client, invoice_pdf):
    r = upload(client, invoice_pdf, "../../etc/passwd<script>.pdf")
    assert r.status_code == 201 and "/" not in r.json()["filename"] and "<" not in r.json()["filename"]
    assert all(p.parent == config.UPLOAD_DIR for p in config.UPLOAD_DIR.iterdir())


# ---------------------------------------------------------------- extraction
def test_extraction_facture_native(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    r = extract(client, doc_id)
    assert r.status_code == 200
    res = r.json()
    assert res["status"] == "done" and res["doc_type"] == "facture"
    assert field(res, "numero_facture")["final_value"] == "FA-2026-0123"
    assert field(res, "date_emission")["final_value"] == "2026-03-12"
    assert field(res, "total_ttc")["final_value"] == "1200.00"
    assert res["issues"] == []                                   # HT + TVA = TTC : cohérent


@pytest.mark.skipif(not HAS_TESSERACT, reason="Tesseract non installé")
def test_extraction_image_ocr(client, invoice_png):
    doc_id = upload(client, invoice_png, "scan.png", "image/png").json()["document_id"]
    res = extract(client, doc_id).json()
    assert res["doc_type"] == "facture" and res["mean_ocr_conf"] > 50
    assert field(res, "total_ttc")["final_value"] == "1200.00"
    assert client.get(f"/api/v1/documents/{doc_id}/text", headers=HEADERS).json()["pages"][0]["raw_text"]


def test_changement_manuel_du_type(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    res = extract(client, doc_id, json={"doc_type": "autre"}).json()
    assert res["doc_type"] == "autre" and res["type_confidence"] == 1.0
    assert extract(client, doc_id, json={"doc_type": "inconnu"}).status_code == 422


def test_document_inconnu_404(client):
    assert extract(client, "00000000-0000-0000-0000-000000000000").status_code == 404
    assert extract(client, "pas-un-uuid").status_code == 404


# ---------------------------------------------------------------- correction
def test_correction_et_revalidation(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    extract(client, doc_id)
    url = f"/api/v1/documents/{doc_id}/fields"
    r = client.put(url, headers=HEADERS, json={"fields": [{"name": "total_ttc", "value": "1300.00"}]})
    assert r.status_code == 200
    res = r.json()
    assert field(res, "total_ttc")["corrected"] and field(res, "total_ttc")["final_value"] == "1300.00"
    assert any("Incohérence" in i["message"] for i in res["issues"])     # revalidation
    r = client.put(url, headers=HEADERS, json={"fields": [{"name": "total_ttc", "value": "1200.00"}]})
    assert r.json()["issues"] == []


def test_correction_avant_extraction_409(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    r = client.put(f"/api/v1/documents/{doc_id}/fields", headers=HEADERS,
                   json={"fields": [{"name": "total_ttc", "value": "1"}]})
    assert r.status_code == 409


def test_correction_champ_inconnu_422(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    extract(client, doc_id)
    r = client.put(f"/api/v1/documents/{doc_id}/fields", headers=HEADERS,
                   json={"fields": [{"name": "nimporte_quoi", "value": "x"}]})
    assert r.status_code == 422


# ---------------------------------------------------------------- export & suppression
def test_export_json_et_xlsx(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    extract(client, doc_id)
    j = client.get(f"/api/v1/documents/{doc_id}/export?format=json", headers=HEADERS)
    assert j.status_code == 200 and j.json()["doc_type"] == "facture"
    x = client.get(f"/api/v1/documents/{doc_id}/export?format=xlsx", headers=HEADERS)
    ws = load_workbook(io.BytesIO(x.content))["Champs"]
    assert ws["A1"].value == "Champ" and any(r[0].value == "total_ttc" and r[1].value == "1200.00"
                                            for r in ws.iter_rows(min_row=2))
    assert client.get(f"/api/v1/documents/{doc_id}/export?format=csv", headers=HEADERS).status_code == 422


def test_export_avant_extraction_409(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    assert client.get(f"/api/v1/documents/{doc_id}/export", headers=HEADERS).status_code == 409


def test_suppression_des_donnees(client, invoice_pdf):
    doc_id = upload(client, invoice_pdf).json()["document_id"]
    extract(client, doc_id)
    assert client.delete(f"/api/v1/documents/{doc_id}", headers=HEADERS).status_code == 204
    assert client.get(f"/api/v1/documents/{doc_id}", headers=HEADERS).status_code == 404
    assert list(config.UPLOAD_DIR.iterdir()) == []              # fichier supprimé du disque
