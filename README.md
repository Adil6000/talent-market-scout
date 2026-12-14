# Talent Market Scout Agent

A human-in-the-loop (HITL) AI agent built with **LangGraph**, **LangChain**, and **FastAPI** that turns a hiring request into an evidence-backed **Talent Market Brief** (JSON + Markdown) using live job postings from the Adzuna API.

## What It Does
Given a role, location, and optional details (experience level, work style, currency), the agent:
1. **Assesses clarity** and pauses to ask 1–3 targeted clarifying questions if the request is ambiguous (e.g., *"Engineer, Texas"*), skipping cleanly if it is already clear (e.g., *"Data Analyst, Bangalore"*).
2. **Drafts a search plan** (title variants, location, date range, currency) and pauses for human approval or edits before making live API calls.
3. **Fetches and deduplicates live postings** via Adzuna tool calling (`@tool`), automatically broadening the search and retrying up to 2 times if too few postings are found.
4. **Analyzes postings in parallel batches** using LangGraph's `Send` API, then computes exact compensation medians, IQRs, disclosure rates, and canonicalized skill counts in Python.
5. **Outputs a structured Market Brief** via Pydantic in both JSON and Markdown, complete with confidence tags, hiring outlook, recommendations, and run notes.

## Architecture Highlights
- **Explicit LangGraph `StateGraph`**: Typed `ScoutState` schema across 9 nodes with conditional edges for clarity routing and search-broadening retries.
- **Two HITL Pauses**: Implemented via `interrupt()`, `Command(resume=...)`, and `InMemorySaver` checkpointer on the same `thread_id`.
- **Parallel Map-Reduce (`Send` API)**: Chunks postings into batches of 35 for concurrent LLM extraction and merges results via an `operator.add` reducer.
- **Zero-Hallucination Math**: Deterministic Python computes all medians, percentiles, and counts so every number traces back to real postings.
- **Multi-Model Failover & Long-Term Memory**: Routes across separate Groq model buckets (`openai/gpt-oss-20b` → `qwen/qwen3.8-27b` → `openai/gpt-oss-120b`) with Gemini fallback, and persists user currency preferences across runs using LangGraph `InMemoryStore`.
- **Live SSE Web UI**: Streams real-time progress, inline follow-up cards, skill/employer charts, and one-click JSON/Markdown exports.

## Setup & Installation

```bash
git clone <your-repo-url>
cd talent-market-scout
python -m venv venv

# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# macOS / Linux:
# source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
Add your free API keys to .env:

GROQ_API_KEY (GroqCloud)

GOOGLE_API_KEY (Google AI Studio — fallback)

ADZUNA_APP_ID & ADZUNA_APP_KEY (Adzuna Jobs API)

How to Run
Web App (Recommended):

Bash
uvicorn app:app --reload
Open http://127.0.0.1:8000 in your browser.

Interactive CLI:

Bash
python test_cli.py
Sample Runs
Included in the samples/ folder (both JSON and Markdown):

samples/clear_data_analyst_bangalore.* — Clear request that skips the clarification pause.

samples/ambiguous_engineer_texas.* — Ambiguous request that triggers the clarification pause and resumes with user answers.