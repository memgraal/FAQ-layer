"""Shared dependencies for FAQ API routes."""

import hmac
from collections.abc import AsyncIterator

from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from sqlalchemy.ext.asyncio import AsyncSession

from faq_workbench.settings import settings

_faq_admin_key_header = APIKeyHeader(
    name="X-FAQ-Admin-Key",
    scheme_name="FAQAdminKey",
    auto_error=False,
)


async def require_faq_admin(
    x_faq_admin_key: str | None = Security(_faq_admin_key_header),
) -> None:
    if not settings.admin_api_key:
        raise HTTPException(status_code=503, detail="Административный API FAQ не настроен.")
    if x_faq_admin_key is None or not hmac.compare_digest(x_faq_admin_key, settings.admin_api_key):
        raise HTTPException(status_code=401, detail="Требуется доступ администратора FAQ.")


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    async with request.app.state.session_factory() as session:
        yield session
