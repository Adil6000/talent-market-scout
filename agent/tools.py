import os
import time
from typing import Any, Dict, List
import httpx
from langchain_core.tools import tool

SUPPORTED_COUNTRIES = {"in", "us", "gb", "ca", "au", "de", "fr", "nl", "sg", "za", "nz", "pl", "br"}


@tool
def search_adzuna_jobs(
    query: str,
    location: str = "",
    country_code: str = "in",
    max_days_old: int = 30,
    results_per_page: int = 50,
    page: int = 1,
) -> Dict[str, Any]:
    """
    Search live job postings from the Adzuna Jobs API.
    Returns normalized postings with id, title, company, location, salary_min, salary_max, created, and description.
    """
    app_id = os.getenv("ADZUNA_APP_ID")
    app_key = os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        return {"error": "Missing ADZUNA_APP_ID or ADZUNA_APP_KEY in .env", "postings": [], "total_available": 0}

    cc = country_code.lower() if country_code.lower() in SUPPORTED_COUNTRIES else "us"
    url = f"https://api.adzuna.com/v1/api/jobs/{cc}/search/{page}"
    params = {
        "app_id": app_id,
        "app_key": app_key,
        "what": query,
        "results_per_page": min(max(results_per_page, 10), 50),
        "max_days_old": max_days_old,
        "content-type": "application/json",
    }
    if location and location.lower() not in {"remote", "anywhere", "any"}:
        params["where"] = location

    for attempt in range(2):
        try:
            with httpx.Client(timeout=15.0) as client:
                resp = client.get(url, params=params)
                if resp.status_code == 429:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
                data = resp.json()

            postings: List[Dict[str, Any]] = []
            for item in data.get("results", []):
                postings.append({
                    "id": str(item.get("id", "")),
                    "title": item.get("title", "").strip(),
                    "company": (item.get("company") or {}).get("display_name", "Unknown").strip(),
                    "location": (item.get("location") or {}).get("display_name", location).strip(),
                    "salary_min": item.get("salary_min"),
                    "salary_max": item.get("salary_max"),
                    "salary_is_predicted": str(item.get("salary_is_predicted", "0")) == "1",
                    "created": item.get("created", ""),
                    "description": (item.get("description") or "")[:600],
                    "redirect_url": item.get("redirect_url", ""),
                })
            return {
                "error": None,
                "total_available": data.get("count", len(postings)),
                "postings": postings,
            }
        except httpx.TimeoutException:
            if attempt == 1:
                return {"error": "Adzuna API timed out.", "postings": [], "total_available": 0}
        except Exception as e:
            return {"error": f"Adzuna API error: {str(e)}", "postings": [], "total_available": 0}

    return {"error": "Adzuna API rate limited (429).", "postings": [], "total_available": 0}