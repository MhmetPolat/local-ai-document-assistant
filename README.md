# 🧠 Local AI Document Assistant

> **A Production-Style AI Backend for Local Document Question Answering using FastAPI, Semantic Search and Microsoft Foundry Local**

A production-style Retrieval-Augmented Generation (RAG) system that runs entirely on a local machine. The application allows users to upload PDF documents, performs semantic search using vector embeddings, and generates context-aware answers through a local Large Language Model (LLM), without relying on external cloud AI services.

---

## ✨ Features

- 📄 Upload PDF documents through a web interface
- 🤖 Local LLM inference with Microsoft Foundry Local
- 🔍 Semantic search using Sentence Transformers
- 🧠 Retrieval-Augmented Generation (RAG)
- ⚡ FastAPI REST API
- 📚 Interactive Swagger API documentation
- 🗂 SQLite-based vector storage
- 🧩 Sliding Window chunking with overlap
- 💬 Multi-turn conversation support
- 🎯 Prompt engineering for hallucination reduction
- 🌐 Modern responsive web interface

---

# 🏗️ Architecture

```
                     PDF Document
                          │
                          ▼
                  Text Extraction
                          │
                          ▼
              Sliding Window Chunking
                          │
                          ▼
          Sentence Transformer Embeddings
                          │
                          ▼
                SQLite Vector Database
                          │
                          ▼
              Semantic Similarity Search
                          │
                          ▼
                 Context Construction
                          │
                          ▼
     Microsoft Foundry Local (Phi-3.5-mini)
                          │
                          ▼
                    Generated Answer
```

---

# 🚀 Tech Stack

| Category | Technology |
|----------|------------|
| Language | Python 3 |
| Backend | FastAPI |
| Server | Uvicorn |
| Local LLM | Microsoft Foundry Local |
| Model | Phi-3.5-mini |
| Embedding Model | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |
| Database | SQLite |
| PDF Processing | PyPDF |
| Validation | Pydantic |
| Frontend | HTML, CSS, JavaScript |

---

# 📂 Project Structure

```text
local_rag_assistant/

├── app.py
├── config.py
├── database.py
├── embedding.py
├── ingestion.py
├── retrieval.py
├── llm.py
├── static/
│   ├── index.html
│   ├── style.css
│   └── app.js
├── uploads/
├── requirements.txt
└── README.md
```

---

# ⚙️ Workflow

1. Upload a PDF document.
2. Extract text from the document.
3. Split the text into overlapping chunks.
4. Generate vector embeddings.
5. Store embeddings in SQLite.
6. Ask a question.
7. Retrieve the most relevant chunks using semantic similarity.
8. Build a context-aware prompt.
9. Generate an answer using the local Phi-3.5-mini model.

---

# 📡 REST API

| Method | Endpoint | Description |
|---------|----------|-------------|
| POST | `/documents/upload` | Upload a PDF document |
| POST | `/ask` | Ask a question |
| GET | `/health` | Health check |

Interactive API documentation is automatically available via Swagger UI.

---

# 💡 Key Engineering Decisions

### Sliding Window Chunking

An overlapping chunking strategy was implemented to preserve semantic continuity and improve retrieval accuracy.

### Context Isolation

Previously indexed document embeddings are removed whenever a new document is uploaded, preventing context contamination.

### Hallucination Reduction

The language model is explicitly instructed to answer **only** using the retrieved document context.

### Stateful Conversations

Conversation history is maintained to support follow-up questions and provide a natural chat experience.

---

# 🎯 Learning Outcomes

This project provided hands-on experience with:

- Retrieval-Augmented Generation (RAG)
- AI Backend Development
- FastAPI
- REST API Design
- Vector Embeddings
- Semantic Search
- SQLite
- Prompt Engineering
- Local LLM Deployment
- Production-Style Software Architecture
- Microsoft Foundry Local

---

# 🚀 Future Improvements

- Multiple document support
- Hybrid search (Keyword + Semantic)
- Metadata filtering
- Docker deployment
- Authentication
- Streaming responses
- Better multilingual support
- Monitoring and logging

---

# 📜 License

This project was developed as part of the **Microsoft AI Innovator Program** for educational and portfolio purposes.

---

# 👨‍💻 Author

**Mehmet Polat**

Computer Engineering Student | AI Backend Developer

- GitHub: https://github.com/MhmetPolat
- LinkedIn: https://www.linkedin.com/in/mehmet-polat1/
