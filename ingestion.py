"""
Ingestion module for the RAG system.
Handles reading, chunking, and vectorizing documents (TXT and PDF) 
before storing them in the SQLite vector database.
"""
import json
import os
import sqlite3
from typing import List

from pypdf import PdfReader, errors

from embedding import get_embedding


def read_txt_file(file_path: str) -> str:
    """
    Reads a standard UTF-8 encoded text file and returns its raw text content.
    
    Args:
        file_path (str): The path to the text file.
        
    Returns:
        str: The extracted raw text.
    """
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()


def read_pdf_file(file_path: str) -> str:
    """
    Reads a PDF file using pypdf and extracts text content page by page.
    Includes guardrails for corrupted or encrypted PDF files.
    
    Args:
        file_path (str): The path to the PDF file.
        
    Returns:
        str: The extracted raw text.
        
    Raises:
        ValueError: If the PDF is encrypted, corrupted, or cannot be read.
    """
    try:
        reader = PdfReader(file_path)
        
        if reader.is_encrypted:
            raise ValueError(f"[Ingestion Error] The file '{file_path}' is encrypted. Cannot extract text.")
            
        text_content: str = ""
        for page_num, page in enumerate(reader.pages):
            extracted: str = page.extract_text()
            if extracted:
                text_content += extracted + " "
                
        if not text_content.strip():
            print(f"[Ingestion Warning] No text extracted from '{file_path}'. It might be a scanned image PDF.")
            
        return text_content
        
    except errors.PdfReadError as e:
        raise ValueError(f"[Ingestion Error] Failed to read PDF file '{file_path}'. File might be corrupted. Details: {str(e)}")


def read_and_chunk(file_path: str, chunk_size: int = 1000, chunk_overlap: int = 200) -> List[str]:
    """
    Identifies file extension, extracts text, and applies a Sliding Window overlapping chunker.
    This prevents sentences from being cut in half and preserves context across chunk boundaries.
    
    Args:
        file_path (str): The path to the target document.
        chunk_size (int): Maximum character length of a single chunk.
        chunk_overlap (int): Number of characters a chunk shares with the previous one.
        
    Returns:
        List[str]: A list of semantically preserved text chunks.
        
    Raises:
        FileNotFoundError: If the file does not exist on the filesystem.
        ValueError: If the file format is unsupported or no meaningful chunks are generated.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"[Ingestion Error] The file '{file_path}' was not found on the filesystem.")

    _, ext = os.path.splitext(file_path)
    ext = ext.lower()

    if ext == ".txt":
        print(f"[Ingestion Service] TXT format detected. Processing: {file_path}")
        raw_text: str = read_txt_file(file_path)
    elif ext == ".pdf":
        print(f"[Ingestion Service] PDF format detected. Processing via pypdf: {file_path}")
        raw_text: str = read_pdf_file(file_path)
    else:
        raise ValueError(f"[Ingestion Error] Unsupported file format: '{ext}'. Only .txt and .pdf are supported.")

    # 1. Normalize the text (Clean up excessive newlines and spaces)
    cleaned_text = " ".join(raw_text.split())
    
    # 2. Sliding Window Chunking Algorithm
    chunks: List[str] = []
    start = 0
    text_length = len(cleaned_text)
    
    while start < text_length:
        end = start + chunk_size
        
        # Don't cut words in half; find the nearest space to slice cleanly
        if end < text_length:
            last_space = cleaned_text.rfind(' ', start, end)
            if last_space != -1 and last_space > start:
                end = last_space
                
        chunk = cleaned_text[start:end].strip()
        if chunk:
            chunks.append(chunk)
            
        # Calculate how much to advance the window
        step = end - start
        advance = step - chunk_overlap
        
        # Safety lock against infinite loops if chunk_size is too small relative to overlap
        if advance <= 0:
            advance = 1 
            
        start += advance

    if not chunks:
        raise ValueError(f"[Ingestion Error] Could not generate any meaningful text chunks from '{file_path}'.")
        
    return chunks


def ingest_document(file_path: str, db_path: str = "rag_database.db") -> None:
    """
    Executes the full ingestion pipeline: reading, chunking, embedding, and storing in SQLite.
    Enforces Context Isolation by clearing existing records before insertion.
    
    Args:
        file_path (str): The path to the document to be ingested.
        db_path (str): The path to the SQLite database. Defaults to "rag_database.db".
    """
    chunks: List[str] = read_and_chunk(file_path)
    print(f"[Ingestion Service] Extracted {len(chunks)} chunks with overlapping context from '{file_path}'. Generating embeddings...")

    conn = sqlite3.connect(db_path)
    
    with conn:
        cursor = conn.cursor()

        # Enforcing Context Isolation: Clearing previous documents
        cursor.execute("DELETE FROM document_chunks")
        print("[Ingestion Service] Context isolation complete. Existing records cleared.")

        for idx, chunk in enumerate(chunks, start=1):
            vector: List[float] = get_embedding(chunk)
            json_string: str = json.dumps(vector)

            cursor.execute("""
                INSERT INTO document_chunks (source_file, content, embedding)
                VALUES (?, ?, ?)
            """, (file_path, chunk, json_string))
            
            print(f" -> Processed chunk {idx}/{len(chunks)}")

    conn.close()
    print(f"[Ingestion Service] Successfully ingested '{file_path}' into the database!")