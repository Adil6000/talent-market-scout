import uuid
from langgraph.types import Command
from agent.graph import scout_graph


def run_until_pause_or_end(payload, config):
    """Streams graph nodes live so the terminal never looks stuck."""
    final_state = None
    for chunk in scout_graph.stream(payload, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            if node_name == "__interrupt__":
                return {"__interrupt__": update}
            print(f"  ✓ Finished node: [{node_name}]", flush=True)
            if node_name == "fetch_postings" and isinstance(update, dict):
                print(f"    → Total unique postings gathered so far: {len(update.get('postings', []))}", flush=True)
                if update.get("api_warnings"):
                    print(f"    → Warnings: {update['api_warnings'][-1]}", flush=True)
            elif node_name == "broaden_search" and isinstance(update, dict):
                print(f"    → Broadening search (Retry #{update.get('retry_count')})...", flush=True)
            elif node_name == "compute_metrics" and isinstance(update, dict):
                m = update.get("computed_metrics", {})
                print(f"    → Relevant postings: {m.get('relevant_postings')} | Disclosed salaries: {m.get('compensation', {}).get('disclosed_count')}", flush=True)
            elif node_name == "generate_brief":
                final_state = update
    return final_state or {}


def main():
    print("\n=== Talent Market Scout Agent (Interactive CLI) ===\n")
    role = input("Role (e.g., Data Analyst, AI Engineer, Engineer): ").strip()
    location = input("Location (e.g., Bangalore, Austin, Remote): ").strip()
    seniority = input("Seniority (optional, press ENTER to skip): ").strip() or None
    work_mode = input("Work mode (Remote / Hybrid / On-site, press ENTER to skip): ").strip() or None
    currency = input("Preferred currency (e.g., INR, USD, press ENTER to auto-detect): ").strip().upper() or None

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_input = {
        "user_id": "recruiter_1",
        "raw_request": f"{role} in {location}",
        "role": role,
        "location": location,
        "seniority": seniority,
        "work_mode": work_mode,
        "currency": currency,
    }

    print("\n--- Starting Agent ---")
    result = run_until_pause_or_end(initial_input, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        print(f"\n[AGENT PAUSED]: {payload['message']}")

        if payload["type"] == "clarification":
            answers = []
            for q in payload["questions"]:
                ans = input(f"  Q: {q}\n  Your answer: ").strip()
                answers.append(ans)
            print("\n--- Resuming Agent ---")
            result = run_until_pause_or_end(Command(resume=answers), config)

        elif payload["type"] == "plan_approval":
            plan = payload["search_plan"]
            print(f"  Role: {plan['normalized_role']} | Variants: {plan['title_variants']}")
            print(f"  Location: {plan['location']} ({plan['country_code'].upper()}) | Currency: {plan['currency']} | Last {plan['max_days_old']} days")
            input("  Press ENTER to approve search plan...")
            print("\n--- Fetching & Analyzing Live Postings ---")
            result = run_until_pause_or_end(Command(resume={"approved": True}), config)

    print("\n=== FINAL MARKET BRIEF ===\n")
    print(result.get("market_brief_markdown", "No brief generated."))


if __name__ == "__main__":
    main()