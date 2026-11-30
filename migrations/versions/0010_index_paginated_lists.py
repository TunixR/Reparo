"""index the paginated lists by (created_at, id)

The trace and robot exception lists answer one page, ordered by
``created_at DESC, id DESC``. Without an index on that order, every page of an
unfiltered list, and of a robot key's recoveries, sorted the whole table. This revision
indexes ``(created_at, id)`` on each listed table, which Postgres scans backwards for
the newest-first order, and a key's recoveries by ``(robot_key_id, created_at, id)``.
That index also serves lookups by key alone, so it replaces 0009's
``ix_robotexception_robot_key_id``.

The lists filtered by recovery read a handful of rows through the recovery's indexes and
sort them in memory, so they get no new index.

The indexes are built concurrently and dropped first, as in 0009. The replaced index is
dropped only once its replacement is built.

Revision ID: 0010
Revises: 0009
Create Date: 2026-11-30 10:00:00.000000

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0010"
down_revision: str | Sequence[str] | None = "0009"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# (index, table, columns), as the models declare them.
INDEXES: list[tuple[str, str, list[str]]] = [
    ("ix_robotexception_created_at_id", "robotexception", ["created_at", "id"]),
    (
        "ix_robotexception_robot_key_id_created_at_id",
        "robotexception",
        ["robot_key_id", "created_at", "id"],
    ),
    ("ix_agenttrace_created_at_id", "agenttrace", ["created_at", "id"]),
    ("ix_guitrace_created_at_id", "guitrace", ["created_at", "id"]),
    ("ix_tooltrace_created_at_id", "tooltrace", ["created_at", "id"]),
    ("ix_agentgraphtrace_created_at_id", "agentgraphtrace", ["created_at", "id"]),
]

# (index, table, columns) of the 0009 indexes this revision replaces. Like ``INDEXES``,
# tests/unit/database/test_indexes.py reads it against the models.
REPLACED: list[tuple[str, str, list[str]]] = [
    ("ix_robotexception_robot_key_id", "robotexception", ["robot_key_id"]),
]


def _drop(name: str, table: str) -> None:
    op.drop_index(name, table_name=table, postgresql_concurrently=True, if_exists=True)


def _build(indexes: list[tuple[str, str, list[str]]]) -> None:
    for name, table, columns in indexes:
        _drop(name, table)
        op.create_index(name, table, columns, postgresql_concurrently=True)


def upgrade() -> None:
    """Upgrade schema."""
    with op.get_context().autocommit_block():
        _build(INDEXES)
        for name, table, _ in REPLACED:
            _drop(name, table)


def downgrade() -> None:
    """Downgrade schema."""
    with op.get_context().autocommit_block():
        _build(REPLACED)
        for name, table, _ in reversed(INDEXES):
            _drop(name, table)
