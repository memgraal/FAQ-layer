"""Pydantic DTOs for the standalone FAQ HTTP API."""

from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from faq_workbench.enums import FAQCategory, FAQPriority


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class QuestionSubmission(StrictModel):
    question: str = Field(min_length=3, max_length=1_000)
    answer: str = Field(default="", max_length=4_000)
    conversation_id: str | None = Field(default=None, max_length=128)
    event_id: UUID | None = None


class QuestionSubmissionResponse(StrictModel):
    accepted: bool
    event_id: str
    reason: str | None = None


class CandidateResponse(StrictModel):
    id: int | None = None
    category: str
    question: str
    answer: str = ""
    frequency: int
    score: int
    priority: str
    rationale: str
    source_questions: list[dict[str, object]] = Field(default_factory=list)
    published: bool = False


FAQQuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1_000)]
FAQAnswerText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4_000)]


class CandidateCreate(StrictModel):
    category: FAQCategory
    question: FAQQuestionText
    answer: FAQAnswerText


class CandidatePublication(StrictModel):
    category: FAQCategory | None = None
    question: FAQQuestionText | None = None
    answer: FAQAnswerText | None = None


class PublicFAQItem(StrictModel):
    id: int
    category: str
    question: str
    answer: str = ""


class PublishedFAQResponse(StrictModel):
    items: list[PublicFAQItem]


class CandidateListResponse(StrictModel):
    items: list[CandidateResponse]


class QuestionFrequency(StrictModel):
    question: str
    frequency: int


class QuestionFrequencyResponse(StrictModel):
    total_events: int
    items: list[QuestionFrequency]


class CandidatePublicationResponse(StrictModel):
    published: bool


class AnalysisRebuildResponse(StrictModel):
    status: Literal["in_progress", "skipped", "completed"]
    reason: str | None = None
    total_events: int | None = None
    new_questions: int | None = None
    required_new_questions: int | None = None
    question_count: int | None = None
    semantic_group_count: int | None = None
    items: list[CandidateResponse] | None = None


class HealthResponse(StrictModel):
    status: Literal["ok"]
    database: Literal["ok"]


class AIAnalysisCluster(StrictModel):
    source_indexes: list[int] = Field(min_length=1)
    normalized_question: str = Field(min_length=1, max_length=1_000)
    category: FAQCategory
    frequency: int = Field(ge=1)
    faq_score: int = Field(ge=0, le=100)
    priority: FAQPriority
    rationale: str = Field(min_length=1, max_length=1_000)
    answer: str = Field(default="", max_length=4_000)


class AIAnalysisResponse(StrictModel):
    summary: str = Field(min_length=1, max_length=1_500)
    question_count: int = Field(ge=1)
    clusters: list[AIAnalysisCluster] = Field(min_length=1)


def validate_ai_analysis_response(payload: object, *, expected_question_count: int) -> AIAnalysisResponse:
    """Validate both the HTTP contract and complete, non-duplicated source coverage."""
    try:
        analysis = AIAnalysisResponse.model_validate(payload)
    except ValidationError as exc:
        raise ValueError("AI returned an invalid FAQ analysis response") from exc

    if analysis.question_count != expected_question_count:
        raise ValueError("AI FAQ response has an unexpected question count")

    indexes = [index for cluster in analysis.clusters for index in cluster.source_indexes]
    expected_indexes = set(range(1, expected_question_count + 1))
    if len(indexes) != expected_question_count or set(indexes) != expected_indexes:
        raise ValueError("AI FAQ response must assign every source exactly once")
    return analysis
