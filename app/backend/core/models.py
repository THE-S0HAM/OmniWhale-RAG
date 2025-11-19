"""
Data models for OmniWhale-RAG.
Follows custom spacing style: variable= value
"""

from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum


class FileType(str, Enum):
    """Supported file types"""
    TEXT= "text"
    PDF= "pdf"
    IMAGE= "image"


class DocumentMetadata(BaseModel):
    """Metadata for ingested documents"""
    doc_id: str
    filename: str
    file_type: FileType
    upload_timestamp: datetime= Field(default_factory= datetime.now)
    chunk_count: int= 0
    embedding_model: str


class ChatRequest(BaseModel):
    """Request model for chat endpoint"""
    query: str
    image_context: Optional[str]= None
    top_k: Optional[int]= 5


class SourceReference(BaseModel):
    """Reference to a source document in the response"""
    doc_id: str
    filename: str
    chunk_text: Optional[str]= None
    thumbnail_url: Optional[str]= None
    relevance_score: float


class ChatResponse(BaseModel):
    """Response model for chat endpoint"""
    response: str
    sources: List[SourceReference]
    processing_time: float


class IngestResponse(BaseModel):
    """Response model for ingest endpoint"""
    status: str
    doc_id: str
    message: Optional[str]= None


class ErrorResponse(BaseModel):
    """Error response model"""
    error: str
    message: str
    details: Optional[dict]= None
    timestamp: datetime= Field(default_factory= datetime.now)
