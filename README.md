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
```

## Local Setup & Installation

1. **Clone the repository**
   ```bash
   git clone [https://github.com/Rakesh-ai-cell/palmmind-ai-rag-backend.git](https://github.com/Rakesh-ai-cell/palmmind-ai-rag-backend.git)
   cd palmmind-ai-rag-backend
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables**
   Copy `.env.example` to `.env` and fill in your credentials (`GEMINI_API_KEY`, `QDRANT_URL`, `QDRANT_API_KEY`, `REDIS_URL`).

5. **Run the server**
   ```bash
   uvicorn app.main:app --reload
   ```
   Open `http://127.0.0.1:8000/docs` to test endpoints via Swagger UI.

## API Preview

![FastAPI Swagger UI](Palmmind%20Ai.png)

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `POST` | `/api/v1/ingest` | Upload and index a PDF document into Qdrant |
| `POST` | `/api/v1/chat` | Multi-turn RAG chat with Redis session history and booking triggers |
| `GET` | `/api/v1/bookings` | Retrieve scheduled interview bookings (optional `session_id` filter) |
| `GET` | `/health` | Check API health status |
