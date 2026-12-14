import operator
from typing import Annotated, Any, Dict, List, Optional
from typing_extensions import TypedDict


class BatchState(TypedDict):
    """Sub-state passed to each parallel batch worker via LangGraph Send."""
    target_role: str
    batch_postings: List[Dict[str, Any]]


class ScoutState(TypedDict):
    # User intake
    user_id: str
    raw_request: str
    role: str
    location: str
    seniority: Optional[str]
    work_mode: Optional[str]
    currency: Optional[str]

    # Step 2: Clarification HITL
    is_clear: bool
    clarifying_questions: List[str]
    clarifying_answers: List[str]

    # Step 3: Search Plan & Approval HITL
    search_plan: Dict[str, Any]
    plan_approved: bool

    # Step 3b: Fetching & Retries
    postings: List[Dict[str, Any]]
    retry_count: int
    api_warnings: List[str]

    # Step 4: Parallel Map-Reduce Analysis
    batch_results: Annotated[List[Dict[str, Any]], operator.add]
    computed_metrics: Dict[str, Any]

    # Step 5: Final Outputs
    market_brief_json: Dict[str, Any]
    market_brief_markdown: str