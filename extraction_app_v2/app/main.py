"""API REST FastAPI : import, extraction, correction, export."""
import asyncio
import contextlib
import logging
import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, File, HTTPException, Query, Response, UploadFile

from . import config, db
from .schemas import ExtractRequest, FieldsUpdate, UploadResponse
from .security import require_api_key
from .services.exporter import Exporter
from .services.extractors import get_extractor
from .services.loader import DocumentLoader
from .services.models import FieldResult
from .services.pipeline import Pipeline
from .services.validator import Validator

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        _pipeline = Pipeline()
    return _pipeline


async def _purge_loop():
    """Supprime régulièrement les documents expirés (fichier + données), même sans nouvelle requête."""
    while True:
        await asyncio.sleep(config.PURGE_INTERVAL_S)
        try:
            await asyncio.to_thread(db.purge_expired)
        except Exception as exc:                                   # une erreur ponctuelle n'arrête pas la purge
            logging.getLogger(__name__).warning("Purge impossible : %s", type(exc).__name__)


@asynccontextmanager
async def lifespan(app):
    db.init_db()
    db.purge_expired()
    task = asyncio.create_task(_purge_loop())
    yield
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


app = FastAPI(title="API d'extraction intelligente de documents", version="1.0.0", lifespan=lifespan)
router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_api_key)])
loader, exporter, validator = DocumentLoader(), Exporter(), Validator()

SIGNATURES = [(b"%PDF", "application/pdf"), (b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
              (b"II*\x00", "image/tiff"), (b"MM\x00*", "image/tiff")]
MIN_TEXT_CHARS = 5                                                 # en dessous : aucun texte exploitable


def sniff_mime(content: bytes):
    for sig, mime in SIGNATURES:
        if content.startswith(sig):
            return mime
    return None


def _doc_or_404(doc_id):
    try:
        uuid.UUID(doc_id)
    except ValueError:
        raise HTTPException(404, "Document introuvable")
    doc = db.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document introuvable")
    return doc


def _build_result(doc_id):
    doc = db.get_document(doc_id)
    rows = db.get_fields(doc_id)
    fields, issues = [], []
    if rows:
        frs = {r["name"]: FieldResult(r["name"], r["corrected_value"] if r["corrected_value"] is not None
                                      else r["value"], r["confidence"]) for r in rows}
        issues = [{"field": i.field, "level": i.level, "message": i.message}
                  for i in validator.validate(doc["doc_type"], frs)]
        for r in rows:
            status = frs[r["name"]].validation
            if status != r["validation_status"]:
                db.set_field_status(doc_id, r["name"], status)
            final = r["corrected_value"] if r["corrected_value"] is not None else r["value"]
            fields.append({"name": r["name"], "value": r["value"], "corrected_value": r["corrected_value"],
                           "final_value": final, "confidence": r["confidence"], "bbox": r["bbox"],
                           "validation_status": status, "corrected": r["corrected_value"] is not None})
    texts = db.get_texts(doc_id)
    if doc["status"] == "done" and sum(c.isalnum() for t in texts for c in t["raw_text"]) < MIN_TEXT_CHARS:
        issues.insert(0, {"field": "document", "level": "error",
                          "message": "Aucun texte reconnu : vérifiez que la page n'est pas vide, floue ou trop sombre, puis réimportez-la"})
    return {"document_id": doc_id, "filename": doc["filename"], "status": doc["status"],
            "doc_type": doc["doc_type"], "type_confidence": doc["type_confidence"], "pages": doc["pages"],
            "mean_ocr_conf": round(sum(t["mean_ocr_conf"] for t in texts) / len(texts), 1) if texts else None,
            "fields": fields, "issues": issues}


@app.get("/api/v1/health", tags=["système"])
def health():
    """État du service + diagnostic de l'installation (Tesseract, langues, modèle de classification)."""
    try:
        import pytesseract
        langs = pytesseract.get_languages(config="")
        ocr = {"disponible": True, "langues": langs, "francais": "fra" in langs}
    except Exception:
        ocr = {"disponible": False, "langues": [], "francais": False}
    return {"status": "ok", "ocr": ocr, "modele_classification": config.MODEL_PATH.exists()}


@router.post("/documents/upload", status_code=201, response_model=UploadResponse, tags=["documents"])
async def upload(file: UploadFile = File(...)):
    content = await file.read(config.MAX_SIZE_BYTES + 1)
    if len(content) > config.MAX_SIZE_BYTES:
        raise HTTPException(413, f"Fichier trop volumineux (max {config.MAX_SIZE_BYTES // 1024 // 1024} Mo)")
    if not content:
        raise HTTPException(422, "Fichier vide")
    mime = sniff_mime(content)
    if mime is None:
        raise HTTPException(415, "Format non pris en charge (PDF, PNG, JPEG ou TIFF uniquement)")
    db.init_db()
    doc_id = str(uuid.uuid4())
    path = config.UPLOAD_DIR / f"{doc_id}{config.MIME_EXT[mime]}"
    path.write_bytes(content)
    try:
        pages = loader.count_pages(path, mime)
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "Fichier illisible ou corrompu")
    if pages > config.MAX_PAGES:
        path.unlink(missing_ok=True)
        raise HTTPException(422, f"Trop de pages ({pages} > {config.MAX_PAGES})")
    safe_name = re.sub(r"[^\w.\- ]", "_", Path(file.filename or "document").name)[:120]
    db.create_document(safe_name, mime, len(content), pages, path, doc_id)
    db.purge_expired()
    return UploadResponse(document_id=doc_id, filename=safe_name, mime=mime, size=len(content), pages=pages,
                          status="uploaded", preview_url=f"/api/v1/documents/{doc_id}/preview")


@router.get("/documents/{doc_id}/preview", tags=["documents"])
def preview(doc_id: str):
    doc = _doc_or_404(doc_id)
    return Response(loader.render_first_page(doc["stored_path"], doc["mime"]), media_type="image/png")


@router.post("/documents/{doc_id}/extract", tags=["documents"])
def extract(doc_id: str, body: ExtractRequest = None):
    _doc_or_404(doc_id)
    try:
        get_pipeline().process(doc_id, body.doc_type if body else None)
    except Exception:
        raise HTTPException(500, "Échec du traitement du document")
    return _build_result(doc_id)


@router.get("/documents/{doc_id}", tags=["documents"])
def get_result(doc_id: str):
    _doc_or_404(doc_id)
    return _build_result(doc_id)


@router.get("/documents/{doc_id}/text", tags=["documents"])
def get_text(doc_id: str):
    _doc_or_404(doc_id)
    return {"document_id": doc_id, "pages": db.get_texts(doc_id)}


@router.put("/documents/{doc_id}/fields", tags=["documents"])
def update_fields(doc_id: str, body: FieldsUpdate):
    doc = _doc_or_404(doc_id)
    if doc["status"] != "done":
        raise HTTPException(409, "Le document n'a pas encore été traité")
    known = {r["name"] for r in db.get_fields(doc_id)}
    unknown = [f.name for f in body.fields if f.name not in known]
    if unknown:
        raise HTTPException(422, f"Champ(s) inconnu(s) : {', '.join(unknown)}")
    for f in body.fields:
        db.set_correction(doc_id, f.name, f.value)
    return _build_result(doc_id)                                   # revalidation incluse


@router.get("/documents/{doc_id}/export", tags=["documents"])
def export(doc_id: str, format: str = Query("json", pattern="^(json|xlsx)$")):
    doc = _doc_or_404(doc_id)
    if doc["status"] != "done":
        raise HTTPException(409, "Le document n'a pas encore été traité")
    result = _build_result(doc_id)
    stem = Path(doc["filename"]).stem or "document"
    if format == "xlsx":
        return Response(exporter.to_xlsx(result),
                        media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        headers={"Content-Disposition": f'attachment; filename="{stem}.xlsx"'})
    return Response(exporter.to_json(result), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="{stem}.json"'})


@router.delete("/documents/{doc_id}", status_code=204, tags=["documents"])
def delete(doc_id: str):
    _doc_or_404(doc_id)
    db.delete_document(doc_id)
    return Response(status_code=204)


app.include_router(router)
