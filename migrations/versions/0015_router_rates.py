"""router rates

A router of a provider without a price catalogue (anything but OpenRouter) can carry its
own input and output prices, in dollars per million tokens, which price its runs. They
are set together or not at all, never negative, and never on an OpenRouter router.
Existing routers get none, so they are priced as before.

Revision ID: 0015
Revises: 0014
Create Date: 2026-12-01 14:00:00.000000

"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0015"
down_revision: str | Sequence[str] | None = "0014"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column("router", sa.Column("input_rate", sa.Float(), nullable=True))
    op.add_column("router", sa.Column("output_rate", sa.Float(), nullable=True))
    # A comparison with NULL is unknown, which a CHECK lets through: test for NULL.
    op.create_check_constraint(
        "router_rates_valid",
        "router",
        "(input_rate IS NULL AND output_rate IS NULL)"
        " OR (provider_type <> 'OPENROUTER'"
        " AND input_rate IS NOT NULL AND output_rate IS NOT NULL"
        " AND input_rate >= 0 AND output_rate >= 0)",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint("router_rates_valid", "router", type_="check")
    op.drop_column("router", "output_rate")
    op.drop_column("router", "input_rate")
