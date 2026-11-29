"""Opt-in migration/upsert/constraint tests against real PostgreSQL, isolated by schema."""

import os
from uuid import uuid4

import pytest
from sqlalchemy import create_engine, event, select, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from src.db.models import Team
from src.etl.pipeline import seed_teams

pytestmark = pytest.mark.integration


def test_postgres_migrations_upserts_and_constraints(monkeypatch):
    url = os.getenv("TEST_DATABASE_URL")
    if not url:
        pytest.skip("Set TEST_DATABASE_URL to an isolated PostgreSQL instance")
    admin = create_engine(url)
    schema = "test_" + uuid4().hex
    with admin.begin() as connection:
        connection.execute(text(f'CREATE SCHEMA "{schema}"'))
    db = create_engine(url)

    @event.listens_for(db, "connect")
    def search_path(connection, record):
        with connection.cursor() as cursor:
            cursor.execute(f'SET search_path TO "{schema}"')

    try:
        from src.db import migrate as migration

        monkeypatch.setattr(migration, "engine", lambda: db)
        migration.migrate()
        migration.migrate()
        with Session(db) as session, session.begin():
            seed_teams(session)
            seed_teams(session)
        with Session(db) as session:
            assert len(session.scalars(select(Team)).all()) == 36
        with pytest.raises(IntegrityError), db.begin() as connection:
            connection.execute(
                text(
                    "INSERT INTO matches(season,kickoff_utc,stats_available_at,kickoff_precision,home_team_id,away_team_id,is_finished) VALUES ('2024-25',now(),now(),'minute',1,1,false)"
                )
            )
    finally:
        db.dispose()
        with admin.begin() as connection:
            connection.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
        admin.dispose()
