"""Protected FAQ administration routes."""

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from faq_workbench.database import FAQCandidate, FAQQuestion, FAQQuestionEvent
from faq_workbench.dependencies import get_session, require_faq_admin
from faq_workbench.logging_config import log_event
from faq_workbench.schemas import (
    CandidateListResponse,
    CandidatePublicationResponse,
    CandidateResponse,
    QuestionFrequency,
    QuestionFrequencyResponse,
)

router = APIRouter(prefix="/admin/faq", tags=["FAQ"])
logger = logging.getLogger("faq_workbench.api")
_admin_dependencies = [Depends(require_faq_admin)]


@router.get("/candidates", dependencies=_admin_dependencies, response_model=CandidateListResponse)
async def get_candidates(
    session: AsyncSession = Depends(get_session),
) -> CandidateListResponse:
    result = await session.execute(select(FAQCandidate).order_by(desc(FAQCandidate.frequency), FAQCandidate.id))
    return CandidateListResponse(
        items=[
            CandidateResponse(
                id=row.id,
                category=row.category,
                question=row.normalized_question,
                frequency=row.frequency,
                score=row.faq_score,
                priority=row.priority,
                rationale=row.rationale,
                answer=row.answer,
                source_questions=row.source_questions,
                published=row.is_published,
            )
            for row in result.scalars()
        ]
    )


@router.get("/questions", dependencies=_admin_dependencies, response_model=QuestionFrequencyResponse)
async def get_question_frequencies(
    limit: int = 100,
    session: AsyncSession = Depends(get_session),
) -> QuestionFrequencyResponse:
    limit = max(1, min(limit, 500))
    total_events = await session.scalar(select(func.count()).select_from(FAQQuestionEvent)) or 0
    result = await session.execute(
        select(FAQQuestion.question_text, FAQQuestion.occurrence_count)
        .order_by(desc(FAQQuestion.occurrence_count), desc(FAQQuestion.last_seen_at))
        .limit(limit)
    )
    return QuestionFrequencyResponse(
        total_events=total_events,
        items=[
            QuestionFrequency(question=question, frequency=frequency)
            for question, frequency in result.all()
        ],
    )


@router.post(
    "/candidates/{candidate_id}/publish",
    dependencies=_admin_dependencies,
    response_model=CandidatePublicationResponse,
)
async def publish_candidate(
    candidate_id: int,
    session: AsyncSession = Depends(get_session),
) -> CandidatePublicationResponse:
    candidate = await session.get(FAQCandidate, candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Кандидат FAQ не найден.")
    if not candidate.answer.strip():
        raise HTTPException(
            status_code=422,
            detail="Нельзя опубликовать FAQ без проверенного ответа.",
        )
    candidate.is_published = True
    await session.commit()
    log_event(logger, logging.INFO, "faq.candidate_published", candidate_id=candidate_id)
    return CandidatePublicationResponse(published=True)


@router.delete(
    "/candidates/{candidate_id}",
    dependencies=_admin_dependencies,
    response_model=CandidatePublicationResponse,
)
async def unpublish_candidate(
    candidate_id: int,
    session: AsyncSession = Depends(get_session),
) -> CandidatePublicationResponse:
    candidate = await session.get(FAQCandidate, candidate_id)
    if candidate is None:
        raise HTTPException(status_code=404, detail="Кандидат FAQ не найден.")
    candidate.is_published = False
    await session.commit()
    log_event(logger, logging.INFO, "faq.candidate_unpublished", candidate_id=candidate_id)
    return CandidatePublicationResponse(published=False)
