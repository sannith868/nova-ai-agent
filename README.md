# Nova: Agentic AI Assistant

Nova is an AI agent with a talking robot mascot. The LLM decides by itself which tool to use:
it can **search the web**, **answer questions from your PDFs (RAG)**, **generate images** and
**generate short videos**.

## Features
- **Web answers** with clickable source links (DuckDuckGo search)
- **Chat with your PDFs (RAG):** upload a PDF, ask questions, get answers with file name and page number
- **AI image generation** from a text description
- **AI video generation** (4 to 8 second clips) with a built-in player and download button
- **Reliable:** automatic retry, then a backup model, when the main model is busy (503) or rate limited (429)
- **Voice:** the robot greets you, can read answers aloud, and you can speak your question
- Works with any OpenAI-compatible LLM API (Google Gemini by default; Groq and others by changing `.env`)

## Tech stack
| Part | Technology |
|---|---|
| Backend | Python, FastAPI, Uvicorn |
| LLM | Google Gemini through the OpenAI-compatible API (`openai` SDK) |
| Agent | Tool calling in a ReAct-style loop with a step limit |
| RAG | `pypdf` for text, Gemini embeddings, my own vector store with cosine similarity (`rag.py`) |
| Web search | DuckDuckGo (`ddgs`) |
| Images and video | Pollinations API (`httpx`) |
| Frontend | One HTML file (CSS + JavaScript), Web Speech API for voice |

## Architecture
```
Browser (index.html)
   |  POST /api/chat  {session_id, message}          POST /api/upload (PDF bytes)
   v                                                      |
FastAPI backend (app.py)                                  v
   |  system prompt + history + tool menu          rag.py: PDF -> pages -> chunks
   v                                                       -> embeddings -> vector store
LLM (Gemini) <----------------------------------+
   |                                              |  (loop, max 6 steps)
   |-- asks for a tool --> my code runs it -------+
   |      web_search     DuckDuckGo results
   |      search_docs    top-4 PDF passages (cosine similarity)
   |      generate_image image saved in /media
   |      generate_video mp4 saved in /media
   '-- final answer --> {answer, images, videos, sources} --> Browser
```

## How PDF chat (RAG) works
1. **Upload:** the PDF text is read page by page.
2. **Chunking:** each page is cut into pieces of about 200 words, with 40 words of overlap.
3. **Embeddings:** each chunk becomes a list of numbers (a vector) that represents its meaning.
4. **Store:** vectors are saved in `data/store.json` (they survive a restart).
5. **Question:** the question is turned into a vector the same way.
6. **Search:** cosine similarity finds the 4 closest chunks.
7. **Answer:** the LLM receives only those chunks and must answer from them, citing file and page.

## Setup
```bash
git clone https://github.com/YOUR_USERNAME/nova-ai-agent.git
cd nova-ai-agent
python -m venv venv
venv\Scripts\activate            # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
```
Copy `.env.example` to `.env` and fill it in:
```
LLM_API_KEY=your_gemini_key        # free key: https://aistudio.google.com/api-keys
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai/
LLM_MODEL=gemini-3.8-flash
LLM_FALLBACK_MODEL=gemini-3.5-flash-lite
LLM_EMBED_MODEL=gemini-embedding-001
POLLINATIONS_API_KEY=              # optional: needed for video; key from https://enter.pollinations.ai
```
Run:
```bash
uvicorn app:app --reload
```
Open http://127.0.0.1:8000 in Chrome or Edge and click "Tap to wake up Nova".
Open http://127.0.0.1:8000/api/debug to check which settings the server uses (it never shows keys).

> Never upload your `.env` file. It is listed in `.gitignore`.

## Project structure
```
app.py            backend: settings, tools, agent loop, retry/fallback, API routes
rag.py            RAG engine: PDF reading, chunking, cosine similarity, vector store
static/index.html frontend: chat UI, robot, voice, PDF upload, image and video cards
requirements.txt  Python packages
.env.example      template for your settings
```

## Limitations (honest list)
- The vector store is my own simple JSON store (fine for a few PDFs). For big data, use ChromaDB, FAISS or pgvector.
- Scanned (image-only) PDFs are not supported (no OCR). Limit: 15 MB and about 800 passages per PDF.
- Chat memory and the PDF list are shared by the whole server (single-user demo), no login.
- Video and image quality, speed and free allowance depend on the Pollinations service.
- Free LLM tiers have rate limits.
- No automated tests in the repository yet.

## Roadmap
- Re-ranking and hybrid (keyword + vector) search
- Streaming answers (Server-Sent Events)
- OCR for scanned PDFs
- User accounts and per-user documents
- Automated tests, Docker and deployment
