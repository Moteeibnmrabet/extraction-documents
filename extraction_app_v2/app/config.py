"""Configuration centrale (surchargeable par variables d'environnement)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
DB_PATH = DATA_DIR / "app.db"
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "models" / "classifier.joblib"))

API_KEY = os.getenv("API_KEY", "dev-key")
MAX_SIZE_BYTES = int(os.getenv("MAX_SIZE_MB", "10")) * 1024 * 1024
MAX_PAGES = int(os.getenv("MAX_PAGES", "10"))
RETENTION_HOURS = int(os.getenv("RETENTION_HOURS", "24"))
PURGE_INTERVAL_S = int(os.getenv("PURGE_INTERVAL_S", "600"))   # suppression automatique des documents expirés

OCR_LANG = os.getenv("OCR_LANG", "fra+eng")
OCR_MIN_CONF = 50.0  # sous ce seuil (ou OCR vide) : seconde passe

DOC_TYPES = ["facture", "recu", "contrat", "autre"]
MIME_EXT = {"application/pdf": ".pdf", "image/png": ".png", "image/jpeg": ".jpg", "image/tiff": ".tif"}
