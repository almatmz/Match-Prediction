ALTER TABLE predictions ADD COLUMN prediction_kind VARCHAR(20) NOT NULL DEFAULT 'live';
ALTER TABLE predictions ADD COLUMN fixture_kickoff_utc TIMESTAMPTZ;
ALTER TABLE predictions ADD COLUMN component_probabilities JSONB NOT NULL DEFAULT '{}'::jsonb;
ALTER TABLE predictions ADD CONSTRAINT ck_prediction_kind CHECK (prediction_kind IN ('live','retrospective','preliminary'));
CREATE INDEX ix_predictions_match_version_created ON predictions(match_id,model_version,created_at DESC);
