"""Authentification par clé d'API (en-tête X-API-Key)."""
import secrets

from fastapi import Header, HTTPException

from . import config


def require_api_key(x_api_key: str = Header(default="", alias="X-API-Key")):
    if not x_api_key or not secrets.compare_digest(x_api_key.encode(), config.API_KEY.encode()):
        raise HTTPException(status_code=401, detail="Clé d'API manquante ou invalide")
