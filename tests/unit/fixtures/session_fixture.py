from collections.abc import Iterator

import pytest
from sqlalchemy import Engine, event
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.compiler import compiles
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

import database.engine


@compiles(JSONB, "sqlite")
def _compile_jsonb_sqlite(_type, _compiler, **_kw):  # pyright: ignore[reportUnusedFunction, reportMissingParameterType]
    # SQLite doesn't support JSONB; map to generic JSON.
    return "JSON"


@pytest.fixture(autouse=True)
def flush_db(session: Session):
    """
    Flush the database before each test.

    This fixture ensures that the database is clean before each test runs.
    """
    yield
    meta = SQLModel.metadata
    for table in reversed(meta.sorted_tables):
        _ = session.exec(table.delete())
    session.commit()


@pytest.fixture(name="engine", scope="session")
def engine_fixture():
    """
    Create an in-memory SQLite database for testing.
    """
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )

    SQLModel.metadata.create_all(engine)
    yield engine


@pytest.fixture(name="session", scope="session")
def session_fixture(engine: Engine):
    """
    This fixture provides a clean database session the test session.
    """
    with Session(engine) as session:
        yield session


@pytest.fixture
def statements(engine: Engine) -> Iterator[list[str]]:
    """The SQL statements the engine runs while the test runs."""
    executed: list[str] = []

    def record(*args: object) -> None:
        executed.append(str(args[2]))

    event.listen(engine, "before_cursor_execute", record)
    yield executed
    event.remove(engine, "before_cursor_execute", record)


@pytest.fixture
def app_engine(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> Engine:
    """The test engine, as the engine the app's own sessions open on."""
    monkeypatch.setattr(database.engine, "general_engine", engine)
    return engine


@pytest.fixture
def foreign_keys(engine: Engine) -> Iterator[None]:
    """Foreign keys enforced, ON DELETE actions included, as Postgres always does.

    SQLite ignores them unless the connection turns them on, and several tests insert
    rows whose parents don't exist, so only the tests that need them ask for them.
    """
    with engine.connect() as connection:
        _ = connection.exec_driver_sql("PRAGMA foreign_keys=ON")
    yield
    with engine.connect() as connection:
        _ = connection.exec_driver_sql("PRAGMA foreign_keys=OFF")
