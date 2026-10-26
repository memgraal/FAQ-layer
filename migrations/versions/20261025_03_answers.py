"""Store answer evidence and generated FAQ answers."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "20261025_03"
down_revision = "20261023_02"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("faq_questions", sa.Column(
        "answer_examples", postgresql.JSONB(astext_type=sa.Text()),
        server_default=sa.text("'[]'::jsonb"), nullable=False,
    ))
    op.add_column(
        "faq_candidates",
        sa.Column("answer", sa.Text(), server_default=sa.text("''"), nullable=False),
    )


def downgrade() -> None:
    op.drop_column("faq_candidates", "answer")
    op.drop_column("faq_questions", "answer_examples")
