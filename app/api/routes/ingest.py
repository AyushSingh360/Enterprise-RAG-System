"""
Document ingestion endpoint.
"""

from datetime import datetime, timezone
from pathlib import Path
import uuid

from fastapi import APIRouter, Depends, HTTPException, status, File, UploadFile, Form
from fastapi.responses import JSONResponse

from app.schemas.documents import IngestRequest, IngestResponse
from app.schemas.common import ErrorResponse
from app.api.dependencies import (
    get_ingestion_service,
    get_embedding_service,
    get_vector_store,
)
from app.ingestion.pipeline import IngestionService
from app.core.embeddings import EmbeddingService
from app.core.vector_store import VectorStoreService

router = APIRouter()

UPLOAD_DIR = Path("./data/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest Document",
    description="Ingest a document into the RAG knowledge base.",
    responses={
        200: {"model": IngestResponse},
        400: {
            "model": ErrorResponse,
            "description": "Invalid request or file not found"
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal processing error"
        }
    }
)
async def ingest_document(
    request: IngestRequest,
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> IngestResponse | JSONResponse:
    """
    Ingest a document into the vector store.
    
    Process:
    1. Load document (PDF, DOCX, or Markdown)
    2. Split into semantic chunks
    3. Generate embeddings
    4. Store in FAISS vector store
    
    Args:
        request: Ingestion request with document info.
        
    Returns:
        IngestResponse with ingestion results.
    """
    response = await ingestion_service.ingest(
        request=request,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    
    if not response.success:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="IngestionError",
                message=response.message,
                timestamp=datetime.now(timezone.utc),
            ).model_dump(mode="json"),
        )
    
    return response


@router.post(
    "/ingest/upload",
    response_model=IngestResponse,
    summary="Ingest Document (File Upload)",
    description="Upload and ingest a document file directly.",
    responses={
        200: {"model": IngestResponse},
        400: {
            "model": ErrorResponse,
            "description": "Invalid file type or upload failed"
        },
        500: {
            "model": ErrorResponse,
            "description": "Internal processing error"
        }
    }
)
async def ingest_upload(
    file: UploadFile = File(...),
    metadata: str = Form("{}"),
    ingestion_service: IngestionService = Depends(get_ingestion_service),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    vector_store: VectorStoreService = Depends(get_vector_store),
) -> IngestResponse | JSONResponse:
    """
    Upload and ingest a document file.
    
    Supported file types: PDF, DOCX, Markdown (.md, .txt)
    Max file size: 50MB
    
    Args:
        file: The document file to upload
        metadata: Optional JSON string with additional metadata
        
    Returns:
        IngestResponse with ingestion results.
    """
    import json
    
    # Validate file type
    allowed_types = {
        "application/pdf": "pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "text/markdown": "markdown",
        "text/plain": "markdown",
    }
    
    ext = file.filename.split(".")[-1].lower() if file.filename else ""
    allowed_exts = {"pdf": "pdf", "docx": "docx", "md": "markdown", "txt": "markdown"}
    
    doc_type = None
    if file.content_type in allowed_types:
        doc_type = allowed_types[file.content_type]
    elif ext in allowed_exts:
        doc_type = allowed_exts[ext]
    
    if not doc_type:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="InvalidFileType",
                message="Unsupported file type. Please upload PDF, DOCX, or Markdown files.",
                timestamp=datetime.now(timezone.utc),
            ).model_dump(mode="json"),
        )
    
    # Save uploaded file
    file_id = uuid.uuid4().hex[:12]
    saved_filename = f"{file_id}_{file.filename}"
    file_path = UPLOAD_DIR / saved_filename
    
    content = await file.read()
    
    # Check file size (50MB limit)
    if len(content) > 50 * 1024 * 1024:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="FileTooLarge",
                message="File size exceeds 50MB limit.",
                timestamp=datetime.now(timezone.utc),
            ).model_dump(mode="json"),
        )
    
    with open(file_path, "wb") as f:
        f.write(content)
    
    # Parse metadata
    try:
        meta = json.loads(metadata) if metadata else {}
    except json.JSONDecodeError:
        meta = {}
    
    meta["source"] = file.filename
    
    # Create ingestion request
    request = IngestRequest(
        document_type=doc_type,
        file_path=str(file_path.absolute()),
        metadata=meta,
    )
    
    response = await ingestion_service.ingest(
        request=request,
        embedding_service=embedding_service,
        vector_store=vector_store,
    )
    
    # Clean up uploaded file after ingestion
    try:
        file_path.unlink()
    except Exception:
        pass
    
    if not response.success:
        return JSONResponse(
            status_code=status.HTTP_400_BAD_REQUEST,
            content=ErrorResponse(
                error="IngestionError",
                message=response.message,
                timestamp=datetime.now(timezone.utc),
            ).model_dump(mode="json"),
        )
    
    return response
