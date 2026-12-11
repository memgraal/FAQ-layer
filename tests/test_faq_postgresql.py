"""Exercise the FAQ HTTP lifecycle against the migrated Workbench schema."""

import asyncio
import json
import os
from contextlib import suppress
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import httpx
import pytest
from sqlalchemy import select, update

from faq_workbench.api import questions
from faq_workbench.database import FAQCandidate, FAQQuestion, create_database
from faq_workbench.main import app
from faq_workbench.settings import settings


@pytest.mark.asyncio
async def test_faq_lifecycle_on_postgresql(monkeypatch: pytest.MonkeyPatch) -> None:
    database_url: str = os.environ.get("FAQ_TEST_DATABASE_URL", "")
    if not database_url:
        pytest.skip("Set FAQ_TEST_DATABASE_URL to an empty, migrated test database.")

    factory, engine = create_database(database_url)
    admin: dict[str, str] = {"X-FAQ-Admin-Key": "a" * 32}
    browser: dict[str, str] = {"Origin": "https://shop.example.test"}
    prefix: str = "/api/admin/faq"
    question: str = "Как оплатить заказ Livi?"
    event: dict[str, str] = {
        "question": question,
        "answer": "Оплата картой. Для связи user@example.test.",
        "event_id": str(uuid4()),
    }
    analysis_called: asyncio.Event = asyncio.Event()
    allow_analysis_to_finish: asyncio.Event = asyncio.Event()
    upstream_unavailable: asyncio.Event = asyncio.Event()

    async def analyze(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/admin/faq/analyze"
        assert request.headers["X-Admin-Key"] == "b" * 32
        if upstream_unavailable.is_set():
            return httpx.Response(503)
        payload: dict[str, list[dict[str, object]]] = json.loads(request.content)
        assert payload["questions"] == [
            {
                "text": question,
                "frequency": 1 if not analysis_called.is_set() else 2,
                "variants": [],
                "answer_context": ["Оплата картой. Для связи [email]."],
            }
        ]
        analysis_called.set()
        await allow_analysis_to_finish.wait()
        return httpx.Response(
            200,
            json={
                "summary": "Вопрос об оплате.",
                "question_count": 1,
                "clusters": [
                    {
                        "source_indexes": [1],
                        "normalized_question": question,
                        "category": "доставка и оплата",
                        "frequency": 91,
                        "faq_score": 90,
                        "priority": "высокий",
                        "rationale": "Условия оплаты.",
                    }
                ],
            },
        )

    def embed(_model: str, texts: list[str]) -> list[list[float]]:
        assert texts == [question]
        return [[1.0]]

    monkeypatch.setattr(settings, "allowed_origins", browser["Origin"])
    monkeypatch.setattr(settings, "admin_api_key", admin["X-FAQ-Admin-Key"])
    monkeypatch.setattr(settings, "ai_service_admin_key", "b" * 32)
    monkeypatch.setattr(settings, "analysis_min_new_questions", 50)
    monkeypatch.setattr(questions, "embed_texts", embed)
    monkeypatch.setattr(app.state, "session_factory", factory, raising=False)

    try:
        async with factory() as session:
            assert await session.scalar(select(FAQQuestion.id).limit(1)) is None
            assert await session.scalar(select(FAQCandidate.id).limit(1)) is None
        async with (
            httpx.AsyncClient(
                transport=httpx.MockTransport(analyze), base_url="http://ai"
            ) as upstream,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client,
        ):
            monkeypatch.setattr(app.state, "ai_client", upstream, raising=False)
            assert (await client.post(f"{prefix}/rebuild")).status_code == 401
            assert (
                await client.post(f"{prefix}/rebuild?force=true", headers=admin)
            ).status_code == 409
            manual: httpx.Response = await client.post(
                f"{prefix}/candidates",
                headers=admin,
                json={
                    "category": "гарантия и обслуживание",
                    "question": "Какой срок гарантии?",
                    "answer": "Два года.",
                },
            )
            assert manual.status_code == 201
            manual_id: int = manual.json()["id"]
            received: httpx.Response = await client.post(
                "/api/questions", headers=browser, json=event
            )
            retry: httpx.Response = await client.post(
                "/api/questions", headers=browser, json=event
            )
            assert received.status_code == retry.status_code == 202
            assert received.json() == retry.json()
            skipped: httpx.Response = await client.post(
                f"{prefix}/rebuild", headers=admin
            )
            assert skipped.json()["status"] == "skipped"

            async with factory.begin() as session:
                await session.execute(
                    update(FAQQuestion).values(
                        first_seen_at=datetime.now(timezone.utc) - timedelta(days=2)
                    )
                )

            scheduler: asyncio.Task[None] = asyncio.create_task(
                questions.run_analysis_scheduler(factory, upstream)
            )
            try:
                await asyncio.wait_for(analysis_called.wait(), timeout=5)
                running: httpx.Response = await client.post(
                    f"{prefix}/rebuild?force=true", headers=admin
                )
                assert running.json()["status"] == "in_progress"
                repeat: httpx.Response = await client.post(
                    "/api/questions",
                    headers=browser,
                    json={**event, "event_id": str(uuid4())},
                )
                assert repeat.status_code == 202
                allow_analysis_to_finish.set()
                for _ in range(100):
                    candidates: httpx.Response = await client.get(
                        f"{prefix}/candidates", headers=admin
                    )
                    if len(candidates.json()["items"]) == 2:
                        break
                    await asyncio.sleep(0.02)
                assert len(candidates.json()["items"]) == 2
            finally:
                scheduler.cancel()
                with suppress(asyncio.CancelledError):
                    await scheduler

            generated, manual_draft = candidates.json()["items"]
            assert manual_draft["id"] == manual_id
            assert (
                generated["frequency"]
                == generated["source_questions"][0]["frequency"]
                == 2
            )
            frequencies: httpx.Response = await client.get(
                f"{prefix}/questions", headers=admin
            )
            assert frequencies.json() == {
                "total_events": 2,
                "items": [{"question": question, "frequency": 2}],
            }
            assert (await client.get("/api/faq")).json() == {"items": []}

            candidate_url: str = f"{prefix}/candidates/{generated['id']}"
            assert (
                await client.post(f"{candidate_url}/publish", headers=admin)
            ).status_code == 422
            approved: httpx.Response = await client.post(
                f"{candidate_url}/publish",
                headers=admin,
                json={"answer": "Оплатите заказ банковской картой."},
            )
            assert approved.json() == {"published": True}
            search: httpx.Response = await client.get(
                "/api/faq/search", params={"query": "оплатить Livi"}
            )
            assert [item["answer"] for item in search.json()["items"]] == [
                "Оплатите заказ банковской картой."
            ]
            rebuilt: httpx.Response = await client.post(
                f"{prefix}/rebuild?force=true", headers=admin
            )
            assert rebuilt.json()["status"] == "completed"
            assert rebuilt.json()["items"] == []
            upstream_unavailable.set()
            failed: httpx.Response = await client.post(
                f"{prefix}/rebuild?force=true", headers=admin
            )
            assert failed.status_code == 502
            assert (await client.get("/api/faq")).json() == search.json()
            assert (await client.delete(candidate_url, headers=admin)).json() == {
                "published": False
            }
            assert (await client.get("/api/faq")).json() == {"items": []}
            async with factory() as session:
                assert await session.scalar(select(FAQQuestion.occurrence_count)) == 2
    finally:
        await engine.dispose()
