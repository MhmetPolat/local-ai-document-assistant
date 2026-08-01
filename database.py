"""
Database initialization module for the RAG system.
Handles the creation and setup of the SQLite database and required tables.
"""
import sqlite3 

def init_db(db_name="rag_database.db"):
    """
    Initializes the SQLite database and creates the document_chunks table if it does not exist.
    
    Args:
        db_name (str): The name of the SQLite database file. Defaults to "rag_database.db".
    """
    conn = sqlite3.connect(db_name)

    with conn:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT,
                content TEXT,
                embedding TEXT
            )
        """)
        conn.commit()
        conn.close()