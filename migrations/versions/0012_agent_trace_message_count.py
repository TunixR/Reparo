"""agent trace message count

An agent trace keeps how many messages it logged, next to the messages, so the list of
agent traces shows it without reading them. The traces already stored get the length
of their messages.

Revision ID: 0012
Revises: 0011
Create Date: 2026-12-01 12:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0012"
down_revision: str | Sequence[str] | None = "0011"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column(
        "agenttrace",
        sa.Column("message_count", sa.Integer(), nullable=False, server_default="0"),
    )
    op.execute(
        "UPDATE agenttrace SET message_count = jsonb_array_length(messages)"
        " WHERE jsonb_typeof(messages) = 'array'"
    )
    # The default only backfills existing rows; the application sets the value.
    op.alter_column("agenttrace", "message_count", server_default=None)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_column("agenttrace", "message_count")
