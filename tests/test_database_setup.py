from contextlib import nullcontext
from unittest.mock import MagicMock

import psycopg
import pytest

from reid_pipeline.database import Database


def test_existing_schema_skips_database_create_but_runs_migrations(monkeypatch):
    db = Database("unused")
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = {"active": db.schema}
    monkeypatch.setattr(db, "connect", lambda: nullcontext(connection))

    db.initialize()

    statements = [str(call.args[0]) for call in connection.execute.call_args_list]
    assert not any("CREATE SCHEMA" in statement for statement in statements)
    assert any("CREATE TABLE IF NOT EXISTS recording_imports" in statement for statement in statements)


def test_inaccessible_schema_never_initializes_in_public(monkeypatch):
    db = Database("unused")
    connection = MagicMock()
    connection.execute.return_value.fetchone.return_value = {"active": "public"}
    monkeypatch.setattr(db, "connect", lambda: nullcontext(connection))

    with pytest.raises(psycopg.errors.InsufficientPrivilege):
        db.initialize()

    assert not any("CREATE TABLE" in str(call.args[0]) for call in connection.execute.call_args_list)
