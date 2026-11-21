"""FAQ HTTP routes with compatibility exports for existing imports."""

from faq_workbench.api.admin import (
    get_candidates,
    get_question_frequencies,
    publish_candidate,
    unpublish_candidate,
)
from faq_workbench.api.questions import (
    _normalized,
    _redact,
    router,
    search_published_faq,
    submit_question,
)
from faq_workbench.dependencies import require_faq_admin

__all__ = [
    "_normalized",
    "_redact",
    "get_candidates",
    "get_question_frequencies",
    "publish_candidate",
    "require_faq_admin",
    "router",
    "search_published_faq",
    "submit_question",
    "unpublish_candidate",
]
