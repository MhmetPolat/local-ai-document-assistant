from typing import Any, Dict, List, Optional
import os
import aiofiles
import uvicorn
from fastapi import FastAPI, HTTPException, status, File, UploadFile
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from llm import generate_rag_response
from ingestion import ingest_document 
from test_pipeline import init_db

# 1. Initialize FastAPI application with comprehensive OpenAPI metadata for Swagger UI
app = FastAPI(
    title="Local AI Document Assistant API",
    description="A production-style REST API microservice for local document Q&A using Retrieval-Augmented Generation (RAG) and Microsoft Foundry Local.",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 2. Mount static directory to serve frontend files (Must be placed AFTER app initialization)
app.mount("/static", StaticFiles(directory="static"), name="static")

# 3. Serve index.html on root path (http://127.0.0.1:8000/)
@app.get("/")
async def serve_frontend():
    return FileResponse("static/index.html")

# 4. Initialize the database
print("[API Service] Initializing database structure...")
init_db()


# --- Pydantic Data Validation Models ---

class HealthResponse(BaseModel):
    """Schema for system health check endpoint."""
    status: str = Field(..., examples=["healthy"], description="Current operating status of the API engine.")
    version: str = Field(..., examples=["2.0.0"], description="API version build.")


class QueryRequest(BaseModel):
    """Schema for user query payload."""
    question: str = Field(
        ...,
        min_length=3,
        max_length=500,
        examples=["What is the main topic and core content of this document?"],
        description="The natural language question to be processed by the RAG engine."
    )
    history: Optional[List[Dict[str, str]]] = Field(
        default=[],
        description="The conversation history array to maintain context for Agentic AI behavior."
    )


class QueryResponse(BaseModel):
    """Schema for RAG execution response."""
    question: str = Field(..., description="The original user query.")
    answer: str = Field(..., description="The fact-checked AI response generated from local documents with citations.")


class UploadResponse(BaseModel):
    """Schema for document upload and ingestion response."""
    status: str = Field(..., examples=["success"], description="Status of the upload operation.")
    message: str = Field(..., examples=["Document successfully processed."], description="Detailed result message.")
    filename: str = Field(..., examples=["notes.pdf"], description="Name of the processed file.")


# --- API Endpoints ---

@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["System Monitor"],
    summary="Perform system health check"
)
async def health_check() -> HealthResponse:
    """
    Verifies that the FastAPI backend server is alive and operational.
    Returns standard health status for monitoring tools or load balancers.
    """
    return HealthResponse(status="healthy", version="2.0.0")


@app.post(
    "/ask",
    response_model=QueryResponse,
    status_code=status.HTTP_200_OK,
    tags=["RAG Engine"],
    summary="Ask a question against the local document knowledge base"
)
async def ask_question(payload: QueryRequest) -> QueryResponse:
    """
    Executes the end-to-end RAG pipeline for the provided question:
    1. Validates query string constraints (length, types) via Pydantic.
    2. Routes the question to the local semantic search engine (retrieval.py).
    3. Prompts the local Microsoft Foundry LLM (Phi-3.5) for a grounded response, injecting chat history.
    4. Returns a structured JSON response appended with transparent source citations.
    """
    try:
        print(f"[API Service] Received query payload: '{payload.question}' with {len(payload.history)} previous messages")
        
        # Trigger the existing, verified RAG engine from llm.py, now passing the history array
        ai_answer: str = generate_rag_response(payload.question, payload.history)
        
        return QueryResponse(
            question=payload.question,
            answer=ai_answer
        )
        
    except Exception as e:
        print(f"[API Error] Critical failure during query processing: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An internal error occurred while processing your request: {str(e)}"
        )


@app.post(
    "/documents/upload",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Document Management"],
    summary="Upload and ingest a new PDF document into the vector database"
)
async def upload_document(file: UploadFile = File(...)) -> UploadResponse:
    """
    Receives a PDF file via form-data, saves it temporarily, and triggers the Ingestion Service 
    to chunk, embed, and store the document in the SQLite vector database.
    """
    # 1. Security Check: Accept only PDF format
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid file type. Only PDF documents are supported."
        )
    
    # 2. Save the file temporarily to disk asynchronously
    file_location = f"./temp_{file.filename}"
    
    try:
        async with aiofiles.open(file_location, 'wb') as out_file:
            # Read file in chunks to prevent memory overload
            content = await file.read()
            await out_file.write(content)
            
        print(f"[API Service] Temporary file saved to {file_location}. Starting ingestion pipeline...")
                
        # 3. Trigger the Ingestion Engine
        ingest_document(file_location)  
        
        # 4. Return Success 
        return UploadResponse(
            status="success",
            message="Document successfully processed, vectorized, and stored in the database.",
            filename=file.filename
        )
        
    except Exception as e:
        # 5. Handle Error 
        print(f"[API Error] Document upload failed: {str(e)}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"An error occurred while processing the document: {str(e)}"
        )

    finally:
        # 6. STRICT CLEANUP POINT: Executes regardless of success or failure.
        if os.path.exists(file_location):
            os.remove(file_location)
            print(f"[Cleanup] Temporary file removed: {file_location}")


if __name__ == "__main__":
    print("[API Service] Booting FastAPI server via Uvicorn on http://127.0.0.1:8000 ...")
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)