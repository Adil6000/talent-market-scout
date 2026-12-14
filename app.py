import json
import uuid
from typing import Any, Dict, Optional
from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from langgraph.types import Command

from agent.graph import scout_graph

app = FastAPI(title="Talent Market Scout Agent")
app.mount("/static", StaticFiles(directory="static"), name="static")


class StartRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str] = None
    work_mode: Optional[str] = None
    currency: Optional[str] = None
    user_id: str = "default_recruiter"


class ResumeRequest(BaseModel):
    thread_id: str
    resume_payload: Any


def _sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _stream_graph(payload: Any, thread_id: str):
    config = {"configurable": {"thread_id": thread_id}}
    yield _sse("meta", {"thread_id": thread_id})

    try:
        for chunk in scout_graph.stream(payload, config=config, stream_mode="updates"):
            for node_name, update in chunk.items():
                if node_name == "__interrupt__":
                    interrupt_obj = update[0]
                    yield _sse("interrupt", {
                        "thread_id": thread_id,
                        "payload": interrupt_obj.value,
                    })
                    return

                detail = ""
                if node_name == "fetch_postings" and isinstance(update, dict):
                    detail = f"{len(update.get('postings', []))} unique postings gathered"
                elif node_name == "broaden_search" and isinstance(update, dict):
                    detail = f"Retry #{update.get('retry_count')} — broadening search"
                elif node_name == "analyze_batch":
                    detail = "Parallel batch analyzed"
                elif node_name == "compute_metrics" and isinstance(update, dict):
                    m = update.get("computed_metrics", {})
                    detail = f"{m.get('relevant_postings', 0)} relevant postings verified"
                elif node_name == "generate_brief" and isinstance(update, dict):
                    yield _sse("node", {"node": node_name, "detail": "Brief compiled"})
                    yield _sse("complete", {
                        "thread_id": thread_id,
                        "brief_json": update.get("market_brief_json"),
                        "brief_markdown": update.get("market_brief_markdown"),
                        "metrics": scout_graph.get_state(config).values.get("computed_metrics", {}),
                    })
                    return

                yield _sse("node", {"node": node_name, "detail": detail})
    except Exception as e:
        yield _sse("error", {"message": str(e)})


@app.get("/")
def serve_ui():
    return FileResponse("static/index.html")


@app.post("/api/scout/start")
def start_scout(req: StartRequest):
    thread_id = str(uuid.uuid4())
    initial_input = {
        "user_id": req.user_id,
        "raw_request": f"{req.role} in {req.location}",
        "role": req.role.strip(),
        "location": req.location.strip(),
        "seniority": req.seniority or None,
        "work_mode": req.work_mode or None,
        "currency": req.currency.upper() if req.currency else None,
    }
    return StreamingResponse(
        _stream_graph(initial_input, thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.post("/api/scout/resume")
def resume_scout(req: ResumeRequest):
    return StreamingResponse(
        _stream_graph(Command(resume=req.resume_payload), req.thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )