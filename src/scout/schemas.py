"""Pydantic v2 schemas for structured LLM outputs and normalized data."""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


ConfidenceLevel = Literal["High", "Medium", "Low"]


class HiringOutlook(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class ClarifyingDecision(BaseModel):
    """Structured output for check_clarity node."""

    is_clear: bool = Field(
        description="True only if both a specific job discipline/role and a specific actionable location are present."
    )
    extracted_role: Optional[str] = Field(
        default=None, description="Extracted role if clear or partially specified."
    )
    extracted_location: Optional[str] = Field(
        default=None, description="Extracted location if clear or partially specified."
    )
    extracted_seniority: Optional[str] = Field(
        default=None, description="Extracted seniority level if mentioned."
    )
    extracted_work_mode: Optional[str] = Field(
        default=None, description="Extracted work mode (remote, hybrid, on-site) if mentioned."
    )
    extracted_currency: Optional[str] = Field(
        default=None, description="Extracted 3-letter ISO currency code if mentioned."
    )
    questions: list[str] = Field(
        default_factory=list,
        description="1 to 3 targeted clarifying questions when is_clear is False; empty when True.",
    )

    @field_validator("questions")
    @classmethod
    def validate_questions_length(cls, v: list[str]) -> list[str]:
        cleaned = [q.strip() for q in v if q and q.strip()]
        if len(cleaned) > 3:
            raise ValueError("At most 3 clarifying questions may be asked.")
        return cleaned

    @model_validator(mode="after")
    def validate_clarity_consistency(self) -> "ClarifyingDecision":
        if not self.is_clear and len(self.questions) == 0:
            raise ValueError("Must provide 1 to 3 questions when is_clear is False.")
        if self.is_clear:
            self.questions = []
        return self


class SearchPlan(BaseModel):
    """Structured output for plan_search node."""

    title_variants: list[str] = Field(
        min_length=1,
        max_length=5,
        description="1 to 5 realistic job title search queries.",
    )
    location: str = Field(min_length=1, description="Target location string for job search.")
    country_code: str = Field(
        default="in",
        min_length=2,
        max_length=2,
        description="2-letter lowercase ISO country code supported by Adzuna (e.g., 'in', 'us', 'gb').",
    )
    max_days_old: int = Field(
        default=30,
        ge=1,
        le=365,
        description="Maximum age of postings in days (default 30).",
    )
    target_count: int = Field(
        default=50,
        ge=5,
        le=300,
        description="Target number of deduplicated postings to gather (default 50).",
    )

    @field_validator("country_code")
    @classmethod
    def normalize_country_code(cls, v: str) -> str:
        return v.strip().lower()


class Posting(BaseModel):
    """Normalized representation of a single job posting."""

    id: str
    title: str
    company: str
    location: str
    created: Optional[str] = None
    description: str = ""
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_is_predicted: bool = False
    currency: str = "INR"
    salary_period: Literal["year", "hour", "unknown"] = "year"
    redirect_url: Optional[str] = None


class PostingExtraction(BaseModel):
    """LLM-extracted structured attributes for a single posting within a batch."""

    posting_id: str = Field(description="Exact ID of the posting from the input batch.")
    canonical_employer: str = Field(
        description="Cleaned employer name (or 'Unknown' if missing/confidential)."
    )
    skills: list[str] = Field(
        default_factory=list,
        description="Technical and domain skills explicitly requested in the posting.",
    )


class BatchExtraction(BaseModel):
    """Structured output returned by Gemini for a batch of up to 50 postings."""

    extractions: list[PostingExtraction] = Field(default_factory=list)


class Insight(BaseModel):
    """Single market finding backed by posting evidence."""

    finding: str = Field(min_length=5, description="Specific market insight supported by data.")
    confidence: ConfidenceLevel = Field(
        description="Must be strictly 'High', 'Medium', or 'Low'."
    )
    supporting_postings: int = Field(
        ge=0, description="Exact count of postings backing this insight."
    )

    @field_validator("confidence", mode="before")
    @classmethod
    def validate_confidence(cls, v: str) -> str:
        if not isinstance(v, str):
            raise ValueError("Confidence must be a string: 'High', 'Medium', or 'Low'.")
        normalized = v.strip().capitalize()
        if normalized not in {"High", "Medium", "Low"}:
            raise ValueError(f"Invalid confidence '{v}'. Must be 'High', 'Medium', or 'Low'.")
        return normalized


class Recommendations(BaseModel):
    """Actionable hiring recommendations for the client."""

    suggested_job_title: str = Field(min_length=2)
    salary_band: str = Field(min_length=2)
    top_skills_to_lead_with: list[str] = Field(default_factory=list)


class RunNotes(BaseModel):
    """Audit trail embedded inside the final market brief."""

    questions_asked: list[str] = Field(default_factory=list)
    answers_given: list[str] = Field(default_factory=list)
    postings_analysed: int = Field(ge=0)
    assumptions_made: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """Final structured market brief rendered to JSON and Markdown."""

    role: str
    location: str
    summary: str = Field(
        min_length=10,
        description="2 to 3 sentences summarizing the talent market for this role and location.",
    )
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    outlook_reason: str = Field(
        min_length=5,
        description="One-line reason for the hiring outlook citing a statistic from the run.",
    )
    run_notes: RunNotes
