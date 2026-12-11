from uuid import uuid4

import pytest
from fastapi import BackgroundTasks, FastAPI, HTTPException
from starlette.requests import Request

from faq_workbench.api import submit_question
from faq_workbench.schemas import QuestionSubmission


class FakeResult:
    def __init__(self, value):
        self.value = value

    def scalar_one_or_none(self):
        return self.value

    def scalar_one(self):
        return self.value


class FakeSession:
    def __init__(self, values):
        self.values = iter(values)
        self.committed = False
        self.rolled_back = False
        self.execute_calls = 0

    async def execute(self, _statement):
        self.execute_calls += 1
        return FakeResult(next(self.values))

    async def commit(self):
        self.committed = True

    async def rollback(self):
        self.rolled_back = True

    async def get(self, _model, _identifier):
        return None


def _test_request() -> Request:
    app: FastAPI = FastAPI()
    app.state.session_factory = None
    app.state.ai_client = None
    return Request({"type": "http", "method": "POST", "path": "/api/questions", "headers": [], "app": app})


@pytest.mark.asyncio
async def test_reusing_event_id_for_different_question_rolls_back_new_aggregate():
    session = FakeSession(["new-question-id", None, "other-question-id"])
    payload = QuestionSubmission(question="Как оформить возврат?", event_id=uuid4())

    with pytest.raises(HTTPException) as error:
        await submit_question(
            payload,
            request=_test_request(),
            background_tasks=BackgroundTasks(),
            session=session,
        )

    assert error.value.status_code == 409
    assert session.rolled_back is True
    assert session.committed is False


@pytest.mark.asyncio
async def test_unrelated_question_is_acknowledged_without_database_work():
    session = FakeSession([])
    payload = QuestionSubmission(question="Как пройти к ЗАГСу? +7 999 123-45-67")

    result = await submit_question(
        payload,
        request=_test_request(),
        background_tasks=BackgroundTasks(),
        session=session,
    )

    assert result.accepted is False
    assert result.reason == "no_platform_signal"
    assert session.execute_calls == 0


@pytest.mark.asyncio
async def test_retry_of_same_question_event_is_acknowledged_without_increment():
    session = FakeSession([None, "existing-question-id", None, "existing-question-id"])
    payload = QuestionSubmission(question="Как оформить возврат?", event_id=uuid4())
    background_tasks = BackgroundTasks()

    result = await submit_question(
        payload,
        request=_test_request(),
        background_tasks=background_tasks,
        session=session,
    )

    assert result.accepted is True
    assert session.committed is True
    assert session.rolled_back is False
    assert background_tasks.tasks == []


@pytest.mark.asyncio
async def test_new_aggregate_question_schedules_one_analysis_check():
    session = FakeSession(["new-question-id", "new-event-id", None, None])
    background_tasks = BackgroundTasks()

    result = await submit_question(
        QuestionSubmission(question="Как оформить возврат?", event_id=uuid4()),
        request=_test_request(),
        background_tasks=background_tasks,
        session=session,
    )

    assert result.accepted is True
    assert len(background_tasks.tasks) == 1


@pytest.mark.asyncio
async def test_reusing_event_id_for_another_existing_question_returns_conflict():
    session = FakeSession([None, "current-question-id", None, "different-question-id"])
    payload = QuestionSubmission(question="Как изменить адрес доставки?", event_id=uuid4())

    with pytest.raises(HTTPException) as error:
        await submit_question(
            payload,
            request=_test_request(),
            background_tasks=BackgroundTasks(),
            session=session,
        )

    assert error.value.status_code == 409
    assert session.rolled_back is True
    assert session.committed is False
