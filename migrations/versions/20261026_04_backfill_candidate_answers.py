"""Backfill answers for candidates created before answer propagation was fixed."""

from alembic import op


revision = "20261026_04"
down_revision = "20261025_03"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        """
        UPDATE faq_candidates AS candidate
        SET answer = (
            SELECT source->'answer_context'->>0
            FROM jsonb_array_elements(candidate.source_questions) AS source
            WHERE jsonb_typeof(source->'answer_context') = 'array'
              AND jsonb_array_length(source->'answer_context') > 0
              AND NULLIF(BTRIM(source->'answer_context'->>0), '') IS NOT NULL
            LIMIT 1
        )
        WHERE NULLIF(BTRIM(candidate.answer), '') IS NULL
          AND EXISTS (
              SELECT 1
              FROM jsonb_array_elements(candidate.source_questions) AS source
              WHERE jsonb_typeof(source->'answer_context') = 'array'
                AND jsonb_array_length(source->'answer_context') > 0
                AND NULLIF(BTRIM(source->'answer_context'->>0), '') IS NOT NULL
          )
        """
    )
    op.execute(
        """
        UPDATE faq_candidates
        SET is_published = FALSE
        WHERE NULLIF(BTRIM(answer), '') IS NULL
          AND is_published = TRUE
        """
    )


def downgrade() -> None:
    # The backfilled values are legitimate evidence and must not be erased.
    pass
