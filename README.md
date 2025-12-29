# ModelOps Radar — Web-RAG Change Intelligence for LLM Stacks

Live change intelligence for your GenAI stack — release notes, docs updates, breaking changes, pricing/limits signals, and migration checklists.

This project demonstrates a production-inspired **web-RAG** pipeline:
- **Live web retrieval** using Perplexity (no static PDFs/CSVs, no pasted URLs)
- **Structured outputs** (JSON schema evidence extraction)
- RAG-style **evidence selection** using embeddings
- **OpenAI synthesis** into an actionable “Radar Brief”
- Streamlit UI + exportable reports + Docker + Render deployment steps

---

## Why this project matters
LLM and AI tooling changes are frequent and can break production systems or spike costs.
ModelOps Radar shows how to build a **web-grounded RAG system** that:
- retrieves fresh information automatically,
- selects the most relevant evidence,
- generates a decision-ready plan with traceable sources.

---

## Tech Stack
- Python 3.x
- Streamlit
- Perplexity API (live web retrieval + search results)
- OpenAI API (embeddings + synthesis)
- Docker

---

## Project Structure
```text
streamlit-genai-rag-app/
  streamlit_app/
    app.py
    config.py
    web_search.py
    rag_pipeline.py
    ui_components.py
  .env.example
  requirements.txt
  Dockerfile
  README.md
  .gitignore
```

---

## Local Setup (macOS + PyCharm)

### 1) Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2) Install dependencies
```bash
pip install -r requirements.txt
```

### 3) Configure environment variables
```bash
cp .env.example .env
```

Set:
- `OPENAI_API_KEY=...`
- `PERPLEXITY_API_KEY=...`

> Never commit `.env` (it’s excluded by `.gitignore`).

### 4) Run the app
```bash
streamlit run streamlit_app/app.py
```

---

## Docker (SETUP-2)

### Build
```bash
docker build -t streamlit-genai-rag .
```

### Run locally
```bash
docker run -p 8501:8501 --env-file .env streamlit-genai-rag
```

Open `http://localhost:8501`.

---

## Deployment on Render

### 1) Push to GitHub
```bash
git init
git add .
git commit -m "Initial commit: Streamlit GenAI web-RAG app"
git remote add origin REPO_URL_HERE
git push -u origin main
```

### 2) Create a Render Web Service
- Render → New + → Web Service → connect GitHub repo
- **Build Command:**
```bash
pip install -r requirements.txt
```
- **Start Command:**
```bash
streamlit run streamlit_app/app.py --server.port $PORT --server.address 0.0.0.0
```

### 3) Add Environment Variables (Render UI)
- `OPENAI_API_KEY`
- `PERPLEXITY_API_KEY`
- (optional) `OPENAI_CHAT_MODEL`, `OPENAI_EMBED_MODEL`, `PERPLEXITY_MODEL`

Deploy and use the public URL.

---

## Git & Secrets
- Commit `.gitignore`
- Do NOT commit `.env`
- Commit `.env.example`

---

## About the Author
I’m Bhavesh — a GenAI / AI Engineer with **5 years of experience**, actively seeking **full-time GenAI / AI Engineer roles** in the US.

- GitHub: https://github.com/bhavesh-kalluru
- LinkedIn: https://www.linkedin.com/in/bhaveshkalluru/
- Portfolio: https://kbhavesh.com
- Project Repo: REPO_URL_HERE
