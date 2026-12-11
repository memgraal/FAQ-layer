from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from typing import cast

import httpx
import pytest
from sqlalchemy.ext.asyncio import AsyncSession

from faq_workbench.database import FAQCandidate
from faq_workbench.dependencies import get_session
from faq_workbench.main import app
from faq_workbench.settings import settings


class _Rows:
    def __init__(self, rows: list[FAQCandidate]) -> None:
        self._rows = rows

    def scalars(self) -> _Rows:
        return self

    def __iter__(self) -> Iterator[FAQCandidate]:
        return iter(self._rows)


class _Session:
    def __init__(self, candidate: FAQCandidate) -> None:
        self.candidate = candidate
        self.committed = False

    async def execute(self, _statement: object) -> _Rows:
        return _Rows([self.candidate])

    async def get(
        self, _model: object, _candidate_id: int, *, with_for_update: bool
    ) -> FAQCandidate:
        return self.candidate

    async def commit(self) -> None:
        self.committed = True


@pytest.mark.asyncio
async def test_candidate_can_be_published_and_returned_by_public_faq(monkeypatch):
    candidate = FAQCandidate(
        id=1,
        category="доставка и оплата",
        normalized_question="Как оплатить заказ?",
        answer="Оплатить заказ можно банковской картой.",
        frequency=3,
        faq_score=80,
        priority="высокий",
        rationale="Вопрос часто повторяется.",
        source_indexes=[1],
        source_questions=[],
        source_question_ids=[],
        is_published=False,
    )
    session = _Session(candidate)

    async def override_get_session() -> AsyncIterator[AsyncSession]:
        yield cast(AsyncSession, session)

    app.dependency_overrides[get_session] = override_get_session
    monkeypatch.setattr(settings, "admin_api_key", "a" * 32)
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            unauthorized = await client.post("/api/admin/faq/candidates/1/publish")
            publish = await client.post(
                "/api/admin/faq/candidates/1/publish",
                headers={"X-FAQ-Admin-Key": "a" * 32},
            )
            public_faq = await client.get("/api/faq")
            searched_faq = await client.get(
                "/api/faq/search", params={"query": "оплатить заказ"}
            )
    finally:
        app.dependency_overrides.pop(get_session, None)

    assert unauthorized.status_code == 401
    assert publish.status_code == 200
    assert publish.json() == {"published": True}
    assert session.committed is True
    assert candidate.is_published is True
    assert public_faq.status_code == 200
    assert public_faq.json() == {
        "items": [
            {
                "id": 1,
                "category": "доставка и оплата",
                "question": "Как оплатить заказ?",
                "answer": "Оплатить заказ можно банковской картой.",
            }
        ]
    }
    assert searched_faq.status_code == 200
    assert searched_faq.json() == public_faq.json()
