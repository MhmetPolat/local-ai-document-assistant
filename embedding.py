"""
Embedding service module for the RAG system.
Handles the initialization of the SentenceTransformer model and vector generation.
"""
from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

print(f"[Embedding Service] Loading model '{MODEL_NAME}' into memory...")
embedding_model: SentenceTransformer = SentenceTransformer(MODEL_NAME)
print("[Embedding Service] Model successfully loaded and ready for inference!")


def get_embedding(text: str) -> list[float]:
    """
    Converts the provided input text into a 384-dimensional dense semantic vector.
    
    Args:
        text (str): The raw text string to be embedded.
        
    Returns:
        list[float]: A normalized 384-dimensional floating-point vector as a standard Python list.
        
    Raises:
        ValueError: If the input text is empty or contains only whitespace.
    """
    clean_text: str = text.strip()
    
    if not clean_text:
        raise ValueError("[Embedding Service Error] Input text cannot be empty or whitespace only.")

    vector: np.ndarray = embedding_model.encode(clean_text, normalize_embeddings=True)
    
    return vector.tolist()