"""Public question collection and protected FAQ publication endpoints."""

import asyncio
import logging
import re
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from sqlalchemy import delete, desc, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from faq_workbench.services.batching import should_rebuild_candidates
from faq_workbench.services.clustering import cluster_questions
from faq_workbench.api.admin import (
    get_candidates,
    get_question_frequencies,
    router as admin_router,
    publish_candidate,
    unpublish_candidate,
)
from faq_workbench.database import FAQAnalysisState, FAQCandidate, FAQQuestion, FAQQuestionEvent
from faq_workbench.dependencies import get_session as _session
from faq_workbench.dependencies import require_faq_admin
from faq_workbench.services.embeddings import embed_texts
from faq_workbench.logging_config import log_event
from faq_workbench.schemas import (
    AnalysisRebuildResponse,
    CandidateResponse,
    PublicFAQItem,
    PublishedFAQResponse,
    QuestionSubmission,
    QuestionSubmissionResponse,
    validate_ai_analysis_response,
)
from faq_workbench.settings import settings
from faq_workbench.services.relevance import classify_relevance

router = APIRouter(prefix="/api", tags=["FAQ"])
logger = logging.getLogger("faq_workbench.api")
_automatic_rebuild_lock = asyncio.Lock()


def _redact(text: str) -> str:
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-zА-Яа-я]{2,}\b", "[email]", text)
    text = re.sub(r"(?<!\w)(?:\+?\d[\d\s().-]{8,}\d)(?!\w)", "[телефон]", text)
    return text.strip()


def _normalized(text: str) -> str:
    return " ".join(text.casefold().split())


async def _run_automatic_rebuild(request: Request) -> None:
    """Run thresholded FAQ processing after ingestion without another client call."""
    async with _automatic_rebuild_lock:
        try:
            async with request.app.state.session_factory() as session:
                await _rebuild_candidates(request=request, limit=100, force=False, session=session)
        except HTTPException as exc:
            # Threshold skips, an active lease, and an empty corpus are expected.
            if exc.status_code not in {409}:
                log_event(logger, logging.ERROR, "faq.automatic_rebuild_failed", status_code=exc.status_code)
        except Exception as exc:
            log_event(logger, logging.ERROR, "faq.automatic_rebuild_failed", error_type=type(exc).__name__)


@router.post(
    "/questions",
    status_code=202,
    response_model=QuestionSubmissionResponse,
    response_model_exclude_none=True,
)
async def submit_question(
    payload: QuestionSubmission,
    request: Request,
    background_tasks: BackgroundTasks,
    session: AsyncSession = Depends(_session),
) -> QuestionSubmissionResponse:
    """Store a submitted chat question; event_id makes client retries idempotent."""

    text = _redact(payload.question)
    decision = classify_relevance(text, _redact(payload.answer))
    event_id = str(payload.event_id or uuid4())

    if not decision.relevant:
        log_event(logger, logging.INFO, "faq.question_filtered", reason=decision.reason)
        return QuestionSubmissionResponse(
            accepted=False, event_id=event_id, reason=decision.reason
        )

    normalized = _normalized(text)
    if len(normalized) < 3:
        raise HTTPException(status_code=422, detail="После обработки вопрос слишком короткий.")

    now = datetime.now(timezone.utc)
    question_insert = insert(FAQQuestion).values(
        normalized_text=normalized,
        question_text=text,
        answer_examples=[_redact(payload.answer)] if payload.answer else [],
        occurrence_count=0,
        first_seen_at=now,
        last_seen_at=now,
    ).on_conflict_do_nothing(index_elements=[FAQQuestion.normalized_text]).returning(FAQQuestion.id)

    question_id = (await session.execute(question_insert)).scalar_one_or_none()
    is_new_question = question_id is not None

    if question_id is None:
        question_id = (await session.execute(
            select(FAQQuestion.id).where(FAQQuestion.normalized_text == normalized).with_for_update()
        )).scalar_one()

    event_insert = insert(FAQQuestionEvent).values(
        event_id=event_id,
        question_id=question_id,
        conversation_id=payload.conversation_id,
    ).on_conflict_do_nothing(index_elements=[FAQQuestionEvent.event_id]).returning(FAQQuestionEvent.event_id)

    inserted_event = (await session.execute(event_insert)).scalar_one_or_none()

    if not inserted_event:
        existing_question_id = (await session.execute(
            select(FAQQuestionEvent.question_id).where(
                FAQQuestionEvent.event_id == event_id
            )
        )).scalar_one_or_none()

        if existing_question_id != question_id:
            # Reusing an idempotency key for a different question must not leave
            # an uncounted aggregate row behind or acknowledge the wrong event.
            await session.rollback()
            raise HTTPException(
                status_code=409,
                detail="event_id уже использован для другого вопроса.",
            )

    if inserted_event:
        await session.execute(
            update(FAQQuestion)
            .where(FAQQuestion.id == question_id)
            .values(occurrence_count=FAQQuestion.occurrence_count + 1, last_seen_at=now)
        )
        # Keep existing FAQ priority ordering current without rerunning the model
        # when a known question repeats.
        await session.execute(
            update(FAQCandidate)
            .where(FAQCandidate.source_question_ids.contains([str(question_id)]))
            .values(frequency=FAQCandidate.frequency + 1)
        )
        question = await session.get(FAQQuestion, question_id)
        if question is not None and payload.answer:
            safe_answer = _redact(payload.answer)
            examples = list(question.answer_examples or [])
            if safe_answer not in examples:
                question.answer_examples = (examples + [safe_answer])[-5:]

    await session.commit()

    if inserted_event and is_new_question:
        background_tasks.add_task(_run_automatic_rebuild, request)

    log_event(logger, logging.INFO, "faq.question_received", duplicate_event=not bool(inserted_event))

    return QuestionSubmissionResponse(accepted=True, event_id=event_id)


@router.get("/faq", response_model=PublishedFAQResponse)
async def get_published_faq(
    session: AsyncSession = Depends(_session),
) -> PublishedFAQResponse:
    result = await session.execute(
        select(FAQCandidate).where(
            FAQCandidate.is_published.is_(True),
            FAQCandidate.answer.is_not(None),
            FAQCandidate.answer != "",
        )
        .order_by(desc(FAQCandidate.frequency), FAQCandidate.id)
    )
    candidates = list(result.scalars())
    return PublishedFAQResponse(
        items=[
            PublicFAQItem(
                id=row.id,
                category=row.category,
                question=row.normalized_question,
                answer=row.answer,
            )
            for row in candidates
        ]
    )


@router.get("/faq/search", response_model=PublishedFAQResponse)
async def search_published_faq(
    query: str = Query(min_length=2, max_length=1_000),
    limit: int = Query(default=5, ge=1, le=20),
    session: AsyncSession = Depends(_session),
) -> PublishedFAQResponse:
    """Retrieve reviewed FAQ answers for RAG without exposing draft candidates."""
    terms = list(dict.fromkeys(re.findall(r"[\w-]{2,}", query.casefold())))[:12]
    if not terms:
        return PublishedFAQResponse(items=[])
    document = func.lower(
        FAQCandidate.normalized_question + " " + FAQCandidate.answer
    )
    result = await session.execute(
        select(FAQCandidate).where(
            FAQCandidate.is_published.is_(True),
            FAQCandidate.answer.is_not(None),
            FAQCandidate.answer != "",
            or_(*(document.contains(term) for term in terms)),
        )
        .order_by(desc(FAQCandidate.frequency), FAQCandidate.id)
        .limit(limit)
    )
    return PublishedFAQResponse(
        items=[
            PublicFAQItem(
                id=row.id,
                category=row.category,
                question=row.normalized_question,
                answer=row.answer,
            )
            for row in result.scalars()
        ]
    )


async def _rebuild_candidates(
    request: Request,
    limit: int = 100,
    force: bool = False,
    session: AsyncSession = Depends(_session),
) -> AnalysisRebuildResponse:
    """Thresholded batch analysis; chat submissions never call an AI model."""
    limit = max(1, min(limit, 100))
    now = datetime.now(timezone.utc)
    total_events = await session.scalar(select(func.count()).select_from(FAQQuestionEvent)) or 0
    total_questions = await session.scalar(select(func.count()).select_from(FAQQuestion)) or 0

    # Serialize scheduled/manual rebuilds without holding a DB connection while
    # embedding or waiting for the remote LLM. A lease recovers after process death.
    await session.execute(
        insert(FAQAnalysisState).values(id=1).on_conflict_do_nothing(index_elements=[FAQAnalysisState.id])
    )
    state = (await session.execute(
        select(FAQAnalysisState).where(FAQAnalysisState.id == 1).with_for_update()
    )).scalar_one()
    if state.lock_until and state.lock_until > now:
        await session.rollback()
        return AnalysisRebuildResponse(status="in_progress", total_events=total_events)

    new_questions = max(0, total_questions - state.last_analyzed_question_count)

    if not should_rebuild_candidates(
        force=force,
        new_questions=new_questions,
        last_analyzed_at=state.last_analyzed_at,
        now=now,
        min_new_questions=settings.analysis_min_new_questions,
        min_interval_hours=settings.analysis_min_interval_hours,
    ):
        log_event(
            logger,
            logging.INFO,
            "faq.analysis_skipped",
            total_questions=total_questions,
            new_questions=new_questions,
            required_new_questions=settings.analysis_min_new_questions,
        )
        await session.rollback()
        return AnalysisRebuildResponse(
            status="skipped",
            reason="below_threshold_or_interval",
            new_questions=new_questions,
            required_new_questions=settings.analysis_min_new_questions,
        )

    state.lock_until = now + timedelta(minutes=settings.analysis_lock_minutes)
    await session.commit()
    log_event(
        logger,
        logging.INFO,
        "faq.analysis_started",
        total_questions=total_questions,
        new_questions=new_questions,
    )

    try:
        result = await session.execute(
            select(FAQQuestion).where(FAQQuestion.occurrence_count > 0)
            .order_by(desc(FAQQuestion.occurrence_count), desc(FAQQuestion.last_seen_at))
            .limit(limit)
        )
        source_questions = list(result.scalars())
        if not source_questions:
            raise HTTPException(status_code=409, detail="Пока нет накопленных вопросов для анализа.")

        missing_embeddings = [
            question for question in source_questions
            if question.embedding is None or question.embedding_model != settings.embedding_model
        ]
        if missing_embeddings:
            vectors = await run_in_threadpool(
                embed_texts,
                settings.embedding_model,
                [question.question_text for question in missing_embeddings],
            )
            for question, vector in zip(missing_embeddings, vectors, strict=True):
                question.embedding = vector
                question.embedding_model = settings.embedding_model
            await session.commit()

        groups = cluster_questions(
            source_questions,
            similarity_threshold=settings.embedding_similarity_threshold,
        )
        # Keep the model context bounded even if most input questions are unrelated.
        groups.sort(key=lambda group: group.frequency, reverse=True)
        groups = groups[:100]
        if not groups:
            raise HTTPException(status_code=409, detail="Не удалось сформировать группы вопросов.")
        group_sources = {
            index: [
                {
                    "id": question.id,
                    "question": question.question_text,
                    "frequency": question.occurrence_count,
                    "answer_context": list(question.answer_examples or []),
                }
                for question in group.members
            ]
            for index, group in enumerate(groups, start=1)
        }
        analysis_questions = [group.analysis_input() for group in groups]
        # Do not keep a pooled PostgreSQL connection open while calling the LLM API.
        await session.rollback()

        client: httpx.AsyncClient = request.app.state.ai_client
        if not settings.effective_ai_service_admin_key:
            raise HTTPException(status_code=503, detail="Не настроен доступ к API основной AI-системы.")
        response = await client.post(
            "/api/admin/faq/analyze",
            headers={"X-Admin-Key": settings.effective_ai_service_admin_key},
            json={"questions": analysis_questions},
        )
        if response.is_error:
            log_event(
                logger,
                logging.WARNING,
                "faq.ai_service_rejected",
                upstream_status_code=response.status_code,
            )
            raise HTTPException(status_code=502, detail="AI-система отклонила анализ FAQ.")

        try:
            analysis = validate_ai_analysis_response(
                response.json(),
                expected_question_count=len(groups),
            )
        except (ValueError, httpx.DecodingError) as exc:
            raise HTTPException(
                status_code=502,
                detail="AI-система вернула некорректный анализ FAQ.",
            ) from exc

        candidates = analysis.clusters
        await session.execute(delete(FAQCandidate).where(FAQCandidate.is_published.is_(False)))
        saved_candidates: list[FAQCandidate] = []
        for item in candidates:
            source_data = [
                {
                    "question": source["question"],
                    "frequency": source["frequency"],
                    "answer_context": source.get("answer_context", []),
                }
                for source_index in item.source_indexes
                for source in group_sources.get(source_index, [])
            ]
            source_ids = [
                str(source["id"])
                for source_index in item.source_indexes
                for source in group_sources.get(source_index, [])
            ]
            candidate = FAQCandidate(
                category=item.category,
                normalized_question=item.normalized_question,
                answer=item.answer,
                frequency=item.frequency,
                faq_score=item.faq_score,
                priority=item.priority,
                rationale=item.rationale,
                source_indexes=item.source_indexes,
                source_questions=source_data,
                source_question_ids=source_ids,
                is_published=False,
            )
            session.add(candidate)
            saved_candidates.append(candidate)

        # Flush the whole candidate batch once instead of one database round trip per row.
        await session.flush()
        saved = [
            CandidateResponse(
                id=candidate.id,
                category=candidate.category,
                question=candidate.normalized_question,
                answer=candidate.answer,
                frequency=candidate.frequency,
                score=candidate.faq_score,
                priority=candidate.priority,
                rationale=candidate.rationale,
                source_questions=candidate.source_questions,
            )
            for candidate in saved_candidates
        ]

        state = await session.get(FAQAnalysisState, 1)
        assert state is not None
        state.last_analyzed_question_count = total_questions
        state.last_analyzed_at = datetime.now(timezone.utc)
        state.lock_until = None
        await session.commit()
        log_event(
            logger,
            logging.INFO,
            "faq.candidates_rebuilt",
            question_count=len(source_questions),
            candidate_count=len(saved),
        )
        return AnalysisRebuildResponse(
            status="completed",
            total_events=total_events,
            new_questions=new_questions,
            question_count=len(source_questions),
            semantic_group_count=len(groups),
            items=saved,
        )
    except httpx.TimeoutException as exc:
        await _release_analysis_lease(session, cooldown=True)
        raise HTTPException(status_code=504, detail="AI-система не успела завершить анализ.") from exc
    except httpx.HTTPError as exc:
        await _release_analysis_lease(session, cooldown=True)
        raise HTTPException(status_code=502, detail="Не удалось связаться с AI-системой.") from exc
    except Exception:
        await _release_analysis_lease(session, cooldown=True)
        raise


async def _release_analysis_lease(session: AsyncSession, *, cooldown: bool = False) -> None:
    await session.rollback()
    state = await session.get(FAQAnalysisState, 1)
    if state is not None:
        state.lock_until = (
            datetime.now(timezone.utc) + timedelta(minutes=settings.analysis_lock_minutes)
            if cooldown
            else None
        )
        await session.commit()


router.include_router(admin_router)
