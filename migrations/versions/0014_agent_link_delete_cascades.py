"""agent link delete cascades

Deleting an agent failed when it had tools or sub-agents: the foreign keys of its links
had no ``ON DELETE`` action, so the ORM tried to null a NOT NULL column. This revision
makes the database delete an agent's tool links and its sub-agent links with it (``ON
DELETE CASCADE``), whichever end of a sub-agent link the agent is. The API still refuses
to delete an enabled agent that other agents call as a sub-agent
(``ensure_agent_deletable``); a disabled one, which its parents already skip, takes its
links with it.

Postgres can't change a foreign key's ``ON DELETE`` in place, so each one is dropped and
added again under the name Postgres gave it in ``0001``. Like ``0013``, this runs in the
migration transaction: adding a foreign key scans its table while blocking writes to it
and to ``agent``, but ``agenttool`` and ``subagent`` hold a few rows per agent. The
downgrade restores the foreign keys without ``ON DELETE``.

Revision ID: 0014
Revises: 0013
Create Date: 2026-12-01 13:57:04.373153

"""

from collections.abc import Sequence

from alembic import op

# revision identifiers, used by Alembic.
revision: str = "0014"
down_revision: str | Sequence[str] | None = "0013"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# (name, table, column) of each foreign key to agent.id that now cascades.
FOREIGN_KEYS: list[tuple[str, str, str]] = [
    ("agenttool_agent_id_fkey", "agenttool", "agent_id"),
    ("subagent_parent_agent_id_fkey", "subagent", "parent_agent_id"),
    ("subagent_child_agent_id_fkey", "subagent", "child_agent_id"),
]


def _replace_foreign_keys(*, ondelete: str | None) -> None:
    for name, table, column in FOREIGN_KEYS:
        op.drop_constraint(name, table, type_="foreignkey")
        op.create_foreign_key(name, table, "agent", [column], ["id"], ondelete=ondelete)


def upgrade() -> None:
    """Upgrade schema."""
    _replace_foreign_keys(ondelete="CASCADE")


def downgrade() -> None:
    """Downgrade schema."""
    _replace_foreign_keys(ondelete=None)
