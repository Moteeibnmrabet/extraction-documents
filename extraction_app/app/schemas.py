"""Schémas Pydantic des requêtes et réponses."""
from typing import Literal, Optional

from pydantic import BaseModel, Field


class ExtractRequest(BaseModel):
    doc_type: Optional[Literal["facture", "recu", "contrat", "autre"]] = Field(
        None, description="Force le type de document (changement manuel du type)")


class FieldUpdate(BaseModel):
    name: str = Field(..., min_length=1, max_length=64)
    value: str = Field(..., max_length=1000)


class FieldsUpdate(BaseModel):
    fields: list[FieldUpdate] = Field(..., min_length=1, max_length=50)


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    mime: str
    size: int
    pages: int
    status: str
    preview_url: str
