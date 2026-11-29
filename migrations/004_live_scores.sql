CREATE TABLE fixture_live_states (
    match_id INTEGER PRIMARY KEY REFERENCES matches(id),
    fixture_kickoff_utc TIMESTAMPTZ NOT NULL,
    started BOOLEAN NOT NULL,
    finished BOOLEAN NOT NULL,
    finished_provisional BOOLEAN NOT NULL,
    home_score INTEGER CHECK (home_score IS NULL OR home_score >= 0),
    away_score INTEGER CHECK (away_score IS NULL OR away_score >= 0),
    elapsed_minutes INTEGER CHECK (elapsed_minutes IS NULL OR elapsed_minutes >= 0),
    observed_at TIMESTAMPTZ NOT NULL
);
