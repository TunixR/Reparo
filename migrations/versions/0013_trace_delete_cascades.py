"""trace delete cascades

Deleting an agent trace failed when it had tool traces or sub-agent links: their foreign
keys had no ``ON DELETE`` action, so the ORM tried to null a NOT NULL column. This
revision makes the database delete them with the trace (``ON DELETE CASCADE``), as it
already did for GUI traces. A sub-agent link goes with either of its traces; the trace
at its other end stays.

The rules a ``before_update`` listener checked, which made every update of a link fail,
become constraints: a trace has at most one parent (``ix_subagenttrace_child_trace_id``
becomes unique) and is never its own sub-trace (``subagenttrace_not_self``). The
listener only ever let one parent through, so existing links satisfy both.

Postgres can't change a foreign key's ``ON DELETE`` in place, so each one is dropped and
added again under the name Postgres gave it in ``0001``. Unlike ``0009``, this runs in
the migration transaction: adding a foreign key scans its table while blocking writes to
it and to ``agenttrace``, and the unique index is built the same way, but the scans are of
``tooltrace`` and ``subagenttrace``, one row per tool or sub-agent call, which take
moments. The downgrade restores the foreign keys without ``ON DELETE``, the plain index
and no check.

Revision ID: 0013
Revises: 0012
Create Date: 2026-12-01 10:06:06.856096

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0013"
down_revision: str | Sequence[str] | None = "0012"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# (name, table, column) of each foreign key to agenttrace.id that now cascades.
FOREIGN_KEYS: list[tuple[str, str, str]] = [
    ("tooltrace_agent_trace_id_fkey", "tooltrace", "agent_trace_id"),
    ("subagenttrace_parent_trace_id_fkey", "subagenttrace", "parent_trace_id"),
    ("subagenttrace_child_trace_id_fkey", "subagenttrace", "child_trace_id"),
]


def _replace_foreign_keys(*, ondelete: str | None) -> None:
    for name, table, column in FOREIGN_KEYS:
        op.drop_constraint(name, table, type_="foreignkey")
        op.create_foreign_key(
            name, table, "agenttrace", [column], ["id"], ondelete=ondelete
        )


def _replace_child_index(*, unique: bool) -> None:
    op.drop_index("ix_subagenttrace_child_trace_id", table_name="subagenttrace")
    op.create_index(
        "ix_subagenttrace_child_trace_id",
        "subagenttrace",
        ["child_trace_id"],
        unique=unique,
    )


def upgrade() -> None:
    """Upgrade schema."""
    _replace_foreign_keys(ondelete="CASCADE")
    _replace_child_index(unique=True)
    op.create_check_constraint(
        "subagenttrace_not_self",
        "subagenttrace",
        "parent_trace_id <> child_trace_id",
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_constraint("subagenttrace_not_self", "subagenttrace", type_="check")
    _replace_child_index(unique=False)
    _replace_foreign_keys(ondelete=None)
