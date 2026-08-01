"""
Retrieval module for the RAG system.
Handles vector similarity search and context extraction from the SQLite database
using cosine similarity, with guardrails against hallucinations.
"""
import sqlite3
import json
import numpy as np
from typing import List, Dict, Any
from embedding import get_embedding

# Guardrail: Similarity threshold to prevent hallucination when retrieving irrelevant context
SIMILARITY_THRESHOLD: float = 0.30


def calculate_cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
    """
    Calculates the cosine similarity score between two dimensional vectors.

    Args:
        vec1 (List[float]): The first vector (e.g., query embedding).
        vec2 (List[float]): The second vector (e.g., document chunk embedding).

    Returns:
        float: A similarity score ranging from -1.0 to 1.0, where 1.0 indicates identical directional orientation.
    """
    a = np.array(vec1)
    b = np.array(vec2)
    
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    
    if norm_a == 0 or norm_b == 0:
        return 0.0
        
    return float(np.dot(a, b) / (norm_a * norm_b))


def search_similar_chunks(query_text: str, k: int = 3, db_path: str = "rag_database.db") -> List[Dict[str, Any]]:
    """
    Embeds the user query and searches the SQLite database for the top-k most semantically similar chunks.
    Filters out results below the predefined SIMILARITY_THRESHOLD to prevent LLM hallucinations.

    Args:
        query_text (str): The raw user query string.
        k (int, optional): The maximum number of relevant chunks to retrieve. Defaults to 3.
        db_path (str, optional): The path to the SQLite database file. Defaults to "rag_database.db".

    Returns:
        List[Dict[str, Any]]: A sorted list of dictionaries containing chunk metadata, content, and similarity scores.
    """
    query_vector: List[float] = get_embedding(query_text)
    
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("SELECT id, source_file, content, embedding FROM document_chunks")
        rows = cursor.fetchall()
    
    results: List[Dict[str, Any]] = []
    for row_id, source_file, content, embedding_json in rows:
        db_vector: List[float] = json.loads(embedding_json)
        similarity_score: float = calculate_cosine_similarity(query_vector, db_vector)
        
        if similarity_score >= SIMILARITY_THRESHOLD:
            results.append({
                "id": row_id,
                "source_file": source_file,
                "content": content,
                "score": similarity_score
            })
    
    results.sort(key=lambda x: x["score"], reverse=True)
    top_k_results: List[Dict[str, Any]] = results[:k]
    
    print(f"\n[Retrieval Service] Found {len(top_k_results)} chunks above threshold ({SIMILARITY_THRESHOLD}) for query: '{query_text}'")
    for res in top_k_results:
        print(f" -> Score: {res['score']:.4f} | Source: {res['source_file']}")
        
    return top_k_results