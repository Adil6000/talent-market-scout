```markdown
# Talent Market Scout Agent — Technical Write-Up

## 1. Architecture & State Design
The agent is built as a stateful **LangGraph `StateGraph`** backed by a typed `ScoutState` schema (`agent/state.py`). Rather than relying on a single unconstrained prompt loop, the workflow separates reasoning from computation across 9 explicit nodes:

`intake` → *(Conditional: clear?)* → [`clarify`] → `plan_search` → `approve_plan` → `fetch_postings` → *(Conditional: enough postings?)* → [`broaden_search` (max 2 retries)] → `analyze_batch` *(Parallel `Send` fan-out)* → `compute_metrics` → `generate_brief`.

**Why it is structured this way:**
- **Deterministic math over LLM math**: LLMs often miscalculate medians, percentiles, and counts. The LLM is used strictly for semantic work (relevance filtering and skill extraction), while `compute_metrics` runs pure Python so every figure in the brief traces directly to fetched postings.
- **Parallel Map-Reduce (`Send` API)**: Postings are split into batches of 35 and dispatched concurrently via `Send("analyze_batch", ...)`, merging into `ScoutState.batch_results` through an `operator.add` reducer. This lets the agent handle >200 postings without overflowing context limits.
- **Multi-bucket failover**: Free-tier APIs enforce strict tokens-per-minute (TPM) caps. Lightweight extraction routes across `openai/gpt-oss-20b` → `qwen/qwen3.8-27b`, reserving `openai/gpt-oss-120b` for the final Pydantic `MarketBrief`, with Gemini configured as a final fallback.
- **Long-term memory (`InMemoryStore`)**: User preferences (such as preferred currency) are saved under `("user_prefs", user_id)` and recalled automatically across separate runs.

## 2. Human-in-the-Loop (HITL) Design
The graph includes two pauses powered by LangGraph's `interrupt()` and `InMemorySaver` checkpointer:
1. **Clarification Pause (`clarify`)**: Triggered via conditional edge only when `intake` flags a request as ambiguous (e.g., broad titles like *"Engineer"* or state-wide locations like *"Texas"*). Clear requests skip straight to `plan_search`.
2. **Search Plan Approval (`approve_plan`)**: Shows the drafted title variants, location, and currency so the recruiter can review or edit them before live job searches execute.

Because LangGraph replays a node from line 1 upon `Command(resume=...)`, **no LLM calls are placed before `interrupt()` inside pause nodes**. Instead, `intake` and `plan_search` generate the questions and search plan first, while `clarify` and `approve_plan` solely read state and suspend. The FastAPI backend streams graph events over Server-Sent Events (SSE) and resumes the exact `thread_id` when the user submits the inline UI form.

## 3. Failure Modes (Honest Assessment)
- **Short job snippets**: Adzuna's search API returns truncated descriptions rather than full job postings, which lowers raw skill counts compared to full-text scraping.
- **Sparse salary disclosure**: In many markets, fewer than 10% of postings list compensation. A heuristic normalizes hourly and monthly figures to annual pay, but small sample sizes (`n < 5`) limit statistical reliability—which the agent surfaces explicitly via `Low` confidence tags.
- **Provider rate limits under concurrency**: While multi-model bucket routing prevents single-run TPM errors, heavy simultaneous traffic on free-tier keys can still trigger provider rate limits.

## 4. What's Next
With more time, I would:
1. Replace `InMemorySaver` and `InMemoryStore` with **Postgres-backed persistence** (`PostgresSaver` / `PostgresStore`) so paused threads and user preferences survive restarts.
2. Add a secondary public jobs connector (such as Greenhouse or Lever boards) to enrich full job descriptions for higher-recall skill extraction.
3. Build an automated evaluation suite (pytest + LangSmith) across 20+ role/location pairs to track skill canonicalization, relevance filtering accuracy, and confidence-tag calibration.