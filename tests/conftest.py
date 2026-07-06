from collections.abc import Iterator
from pathlib import Path

import pytest
from sqlalchemy.orm import Session

from fin_safety_eval.database import build_engine, create_schema
from fin_safety_eval.seed import seed_database


@pytest.fixture
def db_session(tmp_path: Path) -> Iterator[Session]:
    database_path = tmp_path / "financial_safety_test.db"
    db_engine = build_engine(f"sqlite:///{database_path}")
    create_schema(db_engine)

    with Session(db_engine, expire_on_commit=False) as session:
        seed_database(session)
        yield session

    db_engine.dispose()
