import logging
from concurrent.futures import Future

from sqlalchemy import Connection, event
from sqlalchemy.orm import SessionTransaction
from sqlmodel import (
    Session,
    select,
)

from database.logging.models import GUITrace, SubAgentTrace
from observability import attributes as attrs
from observability.events import brief, error_type, log_event
from s3.utils import S3Client, S3DeleteError

logger = logging.getLogger(__name__)

# The screenshot keys of the GUI traces a session's transaction deleted, in its `info`.
# They leave S3 only once the transaction commits: a rollback keeps the rows, so it keeps
# their screenshots too. A rolled-back savepoint doesn't drop them; the app uses none.
_DELETED_SCREENSHOTS = "deleted_screenshot_keys"


@event.listens_for(SubAgentTrace, "before_insert")
@event.listens_for(SubAgentTrace, "before_update")
def _validate_sub_agent_trace(_, connection: Connection, target: SubAgentTrace) -> None:  # pyright: ignore[reportUnusedFunction]
    if target.parent_trace_id == target.child_trace_id:
        raise ValueError("A trace cannot be a sub-trace of itself.")

    session = Session(bind=connection)

    if session.exec(
        select(SubAgentTrace).where(
            SubAgentTrace.child_trace_id == target.child_trace_id
        )
    ).first():
        raise ValueError("One trace cannot have multiple parent traces.")

    if session.exec(
        select(SubAgentTrace).where(
            (SubAgentTrace.parent_trace_id == target.parent_trace_id)
            & (SubAgentTrace.child_trace_id == target.child_trace_id)
        )
    ).first():
        raise ValueError("This sub-trace relationship already exists.")

    if session.exec(
        select(SubAgentTrace).where(
            (SubAgentTrace.child_trace_id == target.parent_trace_id)
            & (SubAgentTrace.parent_trace_id == target.child_trace_id)
        )
    ).first():
        raise ValueError("Circular sub-trace relationships are not allowed.")


@event.listens_for(Session, "persistent_to_deleted")
def _collect_deleted_screenshot(session: Session, instance: object) -> None:  # pyright: ignore[reportUnusedFunction]
    if isinstance(instance, GUITrace) and instance.screenshot_key:
        keys: set[str] = session.info.setdefault(_DELETED_SCREENSHOTS, set())
        keys.add(instance.screenshot_key)


@event.listens_for(Session, "after_commit")
def _delete_committed_screenshots(session: Session) -> None:  # pyright: ignore[reportUnusedFunction]
    keys = sorted(session.info.pop(_DELETED_SCREENSHOTS, ()))
    if not keys:
        return
    deleting = S3Client.start_bulk_delete(keys)
    deleting.add_done_callback(lambda done: _log_screenshots_left(done, keys))


@event.listens_for(Session, "after_transaction_end")
def _forget_uncommitted_screenshots(  # pyright: ignore[reportUnusedFunction]
    session: Session, transaction: SessionTransaction
) -> None:
    if transaction.parent is None:
        _ = session.info.pop(_DELETED_SCREENSHOTS, None)


def _log_screenshots_left(deleting: Future[None], keys: list[str]) -> None:
    """Log the screenshots a failed delete left in S3: their rows are gone already."""
    failure = deleting.exception()
    if failure is None:
        return
    log_event(
        logger,
        attrs.EVENT_GUI_SCREENSHOT_DELETE_FAILED,
        {
            attrs.GUI_SCREENSHOT_KEYS: (
                failure.keys if isinstance(failure, S3DeleteError) else keys
            ),
            attrs.ERROR_TYPE: error_type(failure),
            attrs.EXCEPTION_MESSAGE: brief(failure),
        },
        logging.WARNING,
    )
