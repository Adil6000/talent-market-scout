import statistics
from collections import Counter
from typing import Any, Dict, List
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.store.base import BaseStore
from langgraph.types import interrupt

from agent.llm import get_resilient_llm, get_structured_llm
from agent.schemas import (
    BatchAnalysisResult,
    ClarityAssessment,
    MarketBrief,
    SearchPlan,
)
from agent.state import BatchState, ScoutState
from agent.tools import search_adzuna_jobs

# Common skill canonicalization map for extra precision
SKILL_ALIASES = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "js": "JavaScript",
    "ts": "TypeScript",
    "py": "Python",
    "python3": "Python",
    "k8s": "Kubernetes",
    "aws": "AWS",
    "gcp": "Google Cloud",
    "ml": "Machine Learning",
    "ai": "AI",
    "llms": "LLMs",
    "llm": "LLMs",
    "powerbi": "Power BI",
    "ms excel": "Excel",
    "reactjs": "React",
    "react.js": "React",
    "nodejs": "Node.js",
    "node": "Node.js",
    "sql server": "SQL",
}


def _normalize_skill(skill: str) -> str:
    cleaned = skill.strip()
    return SKILL_ALIASES.get(cleaned.lower(), cleaned)


def _normalize_annual_salary(val: float, currency: str) -> float:
    """Heuristic normalization: converts hourly/monthly rates to annual."""
    if currency == "INR":
        if val < 2000:  # likely hourly INR
            return val * 2080
        if val < 150000:  # likely monthly INR
            return val * 12
        return val
    else:  # USD, GBP, EUR, etc.
        if val < 250:  # likely hourly
            return val * 2080
        if val < 12000:  # likely monthly
            return val * 12
        return val


# --- NODE 1: Intake & Clarity Assessment (with Long-Term Memory Store) ---
def intake_node(state: ScoutState, store: BaseStore) -> Dict[str, Any]:
    user_id = state.get("user_id") or "default_user"
    prefs = store.get(("user_prefs", user_id), "defaults")
    saved_currency = prefs.value.get("currency") if prefs else None

    currency = state.get("currency") or saved_currency
    if state.get("currency"):
        store.put(("user_prefs", user_id), "defaults", {"currency": state["currency"]})

    llm = get_structured_llm(ClarityAssessment)
    prompt = f"""Evaluate if this hiring request is specific enough to search a jobs API:
Role: {state.get('role', '')}
Location: {state.get('location', '')}
Seniority: {state.get('seniority') or 'Not specified'}
Work Mode: {state.get('work_mode') or 'Not specified'}
Raw Request: {state.get('raw_request', '')}

Rules:
- Mark is_clear=False if the role is too broad (e.g., "Engineer", "Manager", "Developer" without specialization) OR location is too broad/missing (e.g., "Texas", "India", "USA" without a city or "Remote").
- Mark is_clear=True if both role and city/remote are reasonably specific (e.g., "Data Analyst, Bangalore").
- If is_clear=False, write 1 to 3 short, direct clarifying questions."""

    assessment: ClarityAssessment = llm.invoke([HumanMessage(content=prompt)])
    return {
        "currency": currency,
        "is_clear": assessment.is_clear,
        "clarifying_questions": assessment.questions if not assessment.is_clear else [],
        "retry_count": 0,
        "postings": [],
        "api_warnings": [],
    }


# --- NODE 2: HITL Pause #1 (Clarify Request) ---
def clarify_node(state: ScoutState) -> Dict[str, Any]:
    user_answers = interrupt({
        "type": "clarification",
        "message": "Your hiring request needs a bit more detail before we scout the market.",
        "questions": state["clarifying_questions"],
    })
    if isinstance(user_answers, str):
        answers_list = [user_answers]
    elif isinstance(user_answers, list):
        answers_list = [str(a) for a in user_answers]
    elif isinstance(user_answers, dict):
        answers_list = [f"{k}: {v}" for k, v in user_answers.items()]
    else:
        answers_list = [str(user_answers)]

    return {
        "clarifying_answers": answers_list,
        "is_clear": True,
    }


# --- NODE 3: Plan Search ---
def plan_search_node(state: ScoutState) -> Dict[str, Any]:
    llm = get_structured_llm(SearchPlan)
    qa_context = "\n".join(
        f"Q: {q}\nA: {a}"
        for q, a in zip(state.get("clarifying_questions", []), state.get("clarifying_answers", []))
    )
    prompt = f"""Create a practical job search plan for Adzuna API:
Role: {state.get('role')}
Location: {state.get('location')}
Seniority: {state.get('seniority') or 'Any'}
Work Mode: {state.get('work_mode') or 'Any'}
Preferred Currency: {state.get('currency') or 'Infer from location'}
Clarifications:
{qa_context or 'None'}

Provide 2-3 realistic title variants, the 2-letter Adzuna country_code (in, us, gb, ca, au, de, etc.), and target currency."""

    plan: SearchPlan = llm.invoke([HumanMessage(content=prompt)])
    return {"search_plan": plan.model_dump()}


# --- NODE 4: HITL Pause #2 (Approve or Edit Search Plan) ---
def approve_plan_node(state: ScoutState) -> Dict[str, Any]:
    decision = interrupt({
        "type": "plan_approval",
        "message": "Review the search plan before we fetch live job postings.",
        "search_plan": state["search_plan"],
    })
    updated_plan = dict(state["search_plan"])
    if isinstance(decision, dict) and decision.get("search_plan"):
        updated_plan.update(decision["search_plan"])
    return {"search_plan": updated_plan, "plan_approved": True}


# --- NODE 5: Fetch Postings via LLM Tool Calling ---
def fetch_postings_node(state: ScoutState) -> Dict[str, Any]:
    plan = state["search_plan"]
    llm_with_tools = get_resilient_llm().bind_tools([search_adzuna_jobs])

    prompt = f"""You are a job market data collector. Use the `search_adzuna_jobs` tool to fetch postings for this plan:
Title variants: {plan['title_variants']}
Location: {plan['location']}
Country code: {plan['country_code']}
Max days old: {plan['max_days_old']}

Call `search_adzuna_jobs` once for each title variant (up to 3 calls total) with results_per_page=50."""

    ai_msg = llm_with_tools.invoke([HumanMessage(content=prompt)])
    existing = {p["id"]: p for p in state.get("postings", []) if p.get("id")}
    warnings = list(state.get("api_warnings", []))

    tool_calls = getattr(ai_msg, "tool_calls", []) or []
    # Fallback direct call if model didn't emit tool calls
    if not tool_calls:
        tool_calls = [{
            "name": "search_adzuna_jobs",
            "args": {
                "query": plan["normalized_role"],
                "location": plan["location"],
                "country_code": plan["country_code"],
                "max_days_old": plan["max_days_old"],
                "results_per_page": 50,
            },
        }]

    for tc in tool_calls:
        if tc["name"] == "search_adzuna_jobs":
            res = search_adzuna_jobs.invoke(tc["args"])
            if res.get("error"):
                warnings.append(res["error"])
            for p in res.get("postings", []):
                dedupe_key = p["id"] or f"{p['title'].lower()}|{p['company'].lower()}"
                existing[dedupe_key] = p

    return {
        "postings": list(existing.values()),
        "api_warnings": warnings,
    }


# --- NODE 6: Broaden Search (Retry Loop, max 2) ---
def broaden_search_node(state: ScoutState) -> Dict[str, Any]:
    plan = dict(state["search_plan"])
    retry_num = state.get("retry_count", 0) + 1

    if retry_num == 1:
        # Retry 1: expand date range and broaden title
        plan["max_days_old"] = 60
        base_words = plan["normalized_role"].split()
        broader_title = " ".join(base_words[-2:]) if len(base_words) > 2 else plan["normalized_role"]
        plan["title_variants"] = list(dict.fromkeys([broader_title] + plan["title_variants"]))[:2]
    else:
        # Retry 2: expand location to country-wide
        plan["max_days_old"] = 90
        plan["location"] = ""

    return {
        "search_plan": plan,
        "retry_count": retry_num,
        "api_warnings": state.get("api_warnings", []) + [
            f"Retry #{retry_num}: broadened search (max_days_old={plan['max_days_old']}, location='{plan['location'] or 'Country-wide'}')."
        ],
    }


# --- NODE 7: Parallel Batch Worker (Invoked via LangGraph Send API) ---
def analyze_batch_node(state: BatchState) -> Dict[str, Any]:
    llm = get_structured_llm(BatchAnalysisResult)
    compact_jobs = [
        f"ID: {p['id']} | Title: {p['title']} | Desc: {p['description'][:180]}"
        for p in state["batch_postings"]
    ]
    prompt = f"""Target Role: {state['target_role']}
For each job posting below, extract:
1. `is_relevant`: True if it matches the target role, False if completely unrelated.
2. `skills`: List of concrete technical/domain skills mentioned (canonical names: e.g. 'PostgreSQL', 'Python', 'SQL', 'AWS'). Count each skill once per posting.

Postings:
""" + "\n".join(compact_jobs)

    try:
        result: BatchAnalysisResult = llm.invoke([HumanMessage(content=prompt)])
        return {"batch_results": [item.model_dump() for item in result.items]}
    except Exception:
        # Graceful degradation: keep postings as relevant with empty skills
        fallback = [{"posting_id": p["id"], "skills": [], "is_relevant": True} for p in state["batch_postings"]]
        return {"batch_results": fallback}


# --- NODE 8: Deterministic Metrics Computation (Zero Hallucinated Math) ---
def compute_metrics_node(state: ScoutState) -> Dict[str, Any]:
    postings = state.get("postings", [])
    currency = state["search_plan"].get("currency", "USD")
    batch_map = {item["posting_id"]: item for item in state.get("batch_results", [])}

    relevant_postings = []
    skill_counter = Counter()
    employer_counter = Counter()
    annual_salaries: List[float] = []
    disclosed_count = 0

    for p in postings:
        analysis = batch_map.get(p["id"])
        if analysis and not analysis.get("is_relevant", True):
            continue
        relevant_postings.append(p)

        if p.get("company") and p["company"] != "Unknown":
            employer_counter[p["company"]] += 1

        if analysis:
            unique_skills = {_normalize_skill(s) for s in analysis.get("skills", []) if s.strip()}
            for s in unique_skills:
                skill_counter[s] += 1

        s_min, s_max = p.get("salary_min"), p.get("salary_max")
        if (s_min or s_max) and not p.get("salary_is_predicted", False):
            disclosed_count += 1
            vals = [v for v in (s_min, s_max) if v and v > 0]
            if vals:
                midpoint = sum(vals) / len(vals)
                annual_salaries.append(_normalize_annual_salary(midpoint, currency))

    total_rel = len(relevant_postings)
    comp_stats: Dict[str, Any] = {
        "currency": currency,
        "period": "annual",
        "disclosed_count": disclosed_count,
        "disclosed_pct": round((disclosed_count / total_rel) * 100, 1) if total_rel else 0.0,
        "median": None,
        "p25": None,
        "p75": None,
    }
    if len(annual_salaries) >= 4:
        qs = statistics.quantiles(annual_salaries, n=4)
        comp_stats["p25"] = round(qs[0])
        comp_stats["median"] = round(qs[1])
        comp_stats["p75"] = round(qs[2])
    elif annual_salaries:
        comp_stats["median"] = round(statistics.median(annual_salaries))
        comp_stats["p25"] = round(min(annual_salaries))
        comp_stats["p75"] = round(max(annual_salaries))

    return {
        "computed_metrics": {
            "total_fetched": len(postings),
            "relevant_postings": total_rel,
            "top_employers": employer_counter.most_common(6),
            "top_skills": skill_counter.most_common(12),
            "compensation": comp_stats,
        }
    }


# --- NODE 9: Generate Structured Market Brief (JSON + Markdown) ---
def generate_brief_node(state: ScoutState) -> Dict[str, Any]:
    llm = get_structured_llm(MarketBrief, strong=True)
    metrics = state["computed_metrics"]
    plan = state["search_plan"]

    prompt = f"""You are a Senior Talent Market Intelligence Analyst at Joveo.
Write an evidence-backed Talent Market Brief strictly using the verified metrics below. Never invent numbers.

Role: {plan['normalized_role']}
Location: {plan['location'] or plan['country_code'].upper()}
Verified Metrics:
{metrics}

Questions Asked: {state.get('clarifying_questions', [])}
Answers Given: {state.get('clarifying_answers', [])}
Retries Used: {state.get('retry_count', 0)}
Warnings/Notes: {state.get('api_warnings', [])}

Confidence Tag Rules (strictly enforce):
- High: >= 25 relevant postings backing the insight (or >= 15 disclosed salaries for pay insights).
- Medium: 10 to 24 relevant postings (or 5 to 14 disclosed salaries).
- Low: < 10 relevant postings (or < 5 disclosed salaries).

Provide 4 to 5 crisp insights covering Demand, Compensation, Top Skills, and Employer Concentration."""

    brief: MarketBrief = llm.invoke([HumanMessage(content=prompt)])
    brief_dict = brief.model_dump()

    # Render clean Editorial Markdown
    md_lines = [
        f"# Talent Market Brief: {brief.role} — {brief.location}",
        "",
        f"**Hiring Outlook:** `{brief.hiring_outlook}` — {brief.hiring_outlook_reason}",
        "",
        "## Executive Summary",
        brief.summary,
        "",
        "## Key Market Insights",
    ]
    for ins in brief.insights:
        md_lines.append(f"- **{ins.title}** `[{ins.confidence} Confidence | n={ins.evidence_count}]`: {ins.detail}")

    md_lines.extend([
        "",
        "## Recommendations",
        f"- **Suggested Job Title:** {brief.recommendations.suggested_title}",
        f"- **Recommended Salary Band:** {brief.recommendations.salary_band}",
        f"- **Top Skills to Lead With:** {', '.join(brief.recommendations.top_skills_to_lead_with)}",
        "",
        "## Run Notes & Methodology",
        f"- **Postings Analyzed:** {brief.run_notes.postings_analyzed} (Retries used: {brief.run_notes.retries_used})",
    ])
    if brief.run_notes.questions_asked:
        md_lines.append(f"- **Clarifications:** " + " | ".join(
            f"Q: {q} → A: {a}" for q, a in zip(brief.run_notes.questions_asked, brief.run_notes.answers_given)
        ))
    for assumption in brief.run_notes.assumptions:
        md_lines.append(f"- **Assumption:** {assumption}")

    return {
        "market_brief_json": brief_dict,
        "market_brief_markdown": "\n".join(md_lines),
    }