"""agent trace cost in dollars

Until this revision, an agent trace's ``cost`` was a million times too high: the model's
rates are in dollars per million tokens, and the cost multiplied them by the tokens
without dividing by a million. The code now stores dollars, and this revision divides
the costs already stored. ``0`` (a trace that never finished) and ``-1`` (the model's
price is unknown) are not prices and stay as they are.

The downgrade multiplies the costs back, so the code it returns to reads them as before.

Revision ID: 0011
Revises: 0010
Create Date: 2026-12-01 10:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0011"
down_revision: str | Sequence[str] | None = "0010"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    # The factor is `TOKENS_PER_RATE`, written out so the revision doesn't change with it.
    op.execute("UPDATE agenttrace SET cost = cost / 1000000 WHERE cost > 0")


def downgrade() -> None:
    """Downgrade schema."""
    op.execute("UPDATE agenttrace SET cost = cost * 1000000 WHERE cost > 0")
