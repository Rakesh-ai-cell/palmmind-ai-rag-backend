# Palm Mind AI — RAG & Interview Booking Backend

A FastAPI backend providing Retrieval-Augmented Generation (RAG) over uploaded PDF documents, multi-turn conversational memory via Redis, vector similarity search via Qdrant, and persistent interview booking management via SQLite.

## Tech Stack

- **Framework:** FastAPI (Python)
- **LLM & Embeddings:** Google Gemini
- **Vector Database:** Qdrant
- **Session Memory:** Redis
- **Relational Storage:** SQLite
- **PDF Parsing:** `pypdf`

## Project Structure

```text
palmmind-ai-rag-backend/
├── app/
│   ├── api/            # FastAPI route handlers (/ingest, /chat, /bookings)
│   ├── core/           # Configuration and SQLite database setup
│   ├── models/         # Pydantic schemas and SQL models
│   ├── services/       # Chunking, embeddings, RAG pipeline, and booking logic
│   └── main.py         # FastAPI application entrypoint
├── .env.example        # Environment variable template
├── .gitignore          # Git ignore rules
├── Palmmind Ai.png     # Swagger UI preview screenshot
├── requirements.txt    # Python dependencies
└── sample_role.txt     # Sample role context/data
