"""
Test pipeline module for the RAG system.
Provides an isolated verification script to test the end-to-end architecture including
database initialization, document ingestion, and LLM querying without starting the API.
"""
import os
import sqlite3

from ingestion import ingest_document
from llm import generate_rag_response


def init_db(db_path: str = "rag_database.db") -> None:
    """
    Initializes the SQLite database and creates the document_chunks table if it does not exist.

    Args:
        db_path (str, optional): The target SQLite database file. Defaults to "rag_database.db".
    """
    with sqlite3.connect(db_path) as conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT,
                content TEXT,
                embedding TEXT
            )
        """)


def run_pipeline_test() -> None:
    """
    Executes the end-to-end verification test for the RAG architecture.
    Handles database initialization, document ingestion, semantic search, and LLM response generation.
    """
    print("\n" + "=" * 60)
    print(" 🚀 RAG SYSTEM END-TO-END TEST PIPELINE ")
    print("=" * 60)

    print("\n[Step 0] Checking database initialization...")
    init_db()
    print("--> Database is ready!")

    target_document: str = "notlar.pdf"

    if not os.path.exists(target_document):
        print(f"\n[WARNING] '{target_document}' was not found in the root directory!")
        print(f"Please place a valid PDF file named '{target_document}' into the project folder or update the file path.")
        return

    print(f"\n[Step 1] Reading, chunking, and generating embeddings for '{target_document}'...")
    ingest_document(target_document)

    query: str = "What is the main topic and core content of this document?"

    print(f"\n[Step 2] Querying the local RAG engine:")
    print(f"QUERY: \"{query}\"")
    print("--> Searching for semantic chunks and forwarding context to the local Foundry (Phi-3.5) model...\n")

    response: str = generate_rag_response(query)

    print("-" * 60)
    print("🤖 AI RESPONSE:")
    print(response)
    print("-" * 60)
    print("\n✅ Pipeline verification completed successfully!")


if __name__ == "__main__":
    run_pipeline_test()