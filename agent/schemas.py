from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if role and location are specific enough to search jobs.")
    reasoning: str = Field(description="Brief reason why the request is clear or ambiguous.")
    questions: List[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions if is_clear is False.",
    )


class SearchPlan(BaseModel):
    normalized_role: str = Field(description="Clean, standardized job title.")
    title_variants: List[str] = Field(description="2 to 4 realistic job title variants to search.")
    location: str = Field(description="Specific city, region, or country.")
    country_code: str = Field(description="2-letter Adzuna country code: in, us, gb, ca, au, de, etc.")
    currency: str = Field(description="3-letter currency code: INR, USD, GBP, EUR, etc.")
    max_days_old: int = Field(default=30, description="How recent postings should be (e.g., 30 or 60).")
    target_postings: int = Field(default=60, description="Target number of postings to gather.")


class PostingAnalysis(BaseModel):
    posting_id: str
    skills: List[str] = Field(
        default_factory=list,
        description="Canonical technical and domain skills (e.g. 'PostgreSQL' not 'Postgres', 'Python', 'SQL').",
    )
    is_relevant: bool = Field(description="True if this posting genuinely matches the target role.")


class BatchAnalysisResult(BaseModel):
    items: List[PostingAnalysis]


class Insight(BaseModel):
    title: str = Field(description="Short headline for the finding.")
    detail: str = Field(description="Specific, evidence-backed finding citing exact numbers.")
    confidence: Literal["High", "Medium", "Low"]
    evidence_count: int = Field(description="Exact number of postings backing this insight.")


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: str = Field(description="Recommended competitive salary band in target currency/period.")
    top_skills_to_lead_with: List[str] = Field(description="Top 5-7 skills to feature in the JD.")


class RunNotes(BaseModel):
    questions_asked: List[str] = Field(default_factory=list)
    answers_given: List[str] = Field(default_factory=list)
    postings_analyzed: int
    retries_used: int
    assumptions: List[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str = Field(description="2-3 crisp executive sentences on the market.")
    hiring_outlook: Literal["Favourable", "Competitive", "Hard to fill"]
    hiring_outlook_reason: str = Field(description="One-line evidence-backed reason for the outlook.")
    insights: List[Insight]
    recommendations: Recommendations
    run_notes: RunNotes