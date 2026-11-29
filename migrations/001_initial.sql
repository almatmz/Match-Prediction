-- PitchPulse schema v1. Immutable after application.

CREATE TABLE pipeline_runs (
	id VARCHAR(36) NOT NULL, 
	status VARCHAR(20) NOT NULL, 
	started_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	finished_at TIMESTAMP WITH TIME ZONE, 
	details JSONB NOT NULL, 
	PRIMARY KEY (id)
);

CREATE TABLE teams (
	id INTEGER NOT NULL, 
	canonical_name VARCHAR(80) NOT NULL, 
	fd_name VARCHAR(80) NOT NULL, 
	understat_name VARCHAR(80) NOT NULL, 
	fpl_code INTEGER NOT NULL, 
	stadium_name VARCHAR(120) NOT NULL, 
	latitude FLOAT NOT NULL, 
	longitude FLOAT NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (canonical_name), 
	UNIQUE (fd_name), 
	UNIQUE (fpl_code)
);

CREATE TABLE matches (
	id SERIAL NOT NULL, 
	season VARCHAR(7) NOT NULL, 
	gameweek INTEGER, 
	kickoff_utc TIMESTAMP WITH TIME ZONE NOT NULL, 
	kickoff_precision VARCHAR(10) NOT NULL, 
	stats_available_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	home_team_id INTEGER NOT NULL, 
	away_team_id INTEGER NOT NULL, 
	fpl_fixture_id INTEGER, 
	fthg INTEGER, 
	ftag INTEGER, 
	ftr VARCHAR(1), 
	home_xg FLOAT, 
	away_xg FLOAT, 
	home_npxg FLOAT, 
	away_npxg FLOAT, 
	home_deep FLOAT, 
	away_deep FLOAT, 
	home_shots FLOAT, 
	away_shots FLOAT, 
	home_sot FLOAT, 
	away_sot FLOAT, 
	home_ppda FLOAT, 
	away_ppda FLOAT, 
	odds_home FLOAT, 
	odds_draw FLOAT, 
	odds_away FLOAT, 
	odds_source VARCHAR(30), 
	is_finished BOOLEAN NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (season, home_team_id, away_team_id), 
	CHECK (home_team_id <> away_team_id), 
	CHECK (fthg IS NULL OR fthg >= 0), 
	CHECK (ftag IS NULL OR ftag >= 0), 
	CHECK (NOT is_finished OR (fthg IS NOT NULL AND ftag IS NOT NULL AND ftr IS NOT NULL)), 
	CHECK (ftr IS NULL OR ftr IN ('H','D','A')), 
	FOREIGN KEY(home_team_id) REFERENCES teams (id), 
	FOREIGN KEY(away_team_id) REFERENCES teams (id)
);

CREATE TABLE player_availability (
	id SERIAL NOT NULL, 
	season VARCHAR(7) NOT NULL, 
	player_id INTEGER NOT NULL, 
	team_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	status VARCHAR(1) NOT NULL, 
	chance_of_playing INTEGER, 
	recorded_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (season, player_id, recorded_at), 
	FOREIGN KEY(team_id) REFERENCES teams (id)
);

CREATE TABLE player_gw_stats (
	id SERIAL NOT NULL, 
	season VARCHAR(7) NOT NULL, 
	gameweek INTEGER NOT NULL, 
	fixture_id INTEGER NOT NULL, 
	player_id INTEGER NOT NULL, 
	team_id INTEGER NOT NULL, 
	position INTEGER NOT NULL, 
	minutes INTEGER NOT NULL, 
	xg FLOAT, 
	xa FLOAT, 
	ict_index FLOAT, 
	chance_of_playing INTEGER, 
	kickoff_utc TIMESTAMP WITH TIME ZONE NOT NULL, 
	stats_available_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	recorded_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (season, player_id, fixture_id), 
	FOREIGN KEY(team_id) REFERENCES teams (id)
);

CREATE TABLE match_features (
	match_id INTEGER NOT NULL, 
	feature_version VARCHAR(80) NOT NULL, 
	features_json JSONB NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (match_id), 
	FOREIGN KEY(match_id) REFERENCES matches (id)
);

CREATE TABLE predictions (
	id SERIAL NOT NULL, 
	match_id INTEGER NOT NULL, 
	model_version VARCHAR(80) NOT NULL, 
	prob_home FLOAT NOT NULL, 
	prob_draw FLOAT NOT NULL, 
	prob_away FLOAT NOT NULL, 
	lambda_home FLOAT NOT NULL, 
	lambda_away FLOAT NOT NULL, 
	score_matrix JSONB NOT NULL, 
	shap_top_factors JSONB NOT NULL, 
	markets JSONB NOT NULL, 
	matrix_tail_mass FLOAT NOT NULL, 
	as_of TIMESTAMP WITH TIME ZONE NOT NULL, 
	created_at TIMESTAMP WITH TIME ZONE NOT NULL, 
	PRIMARY KEY (id), 
	UNIQUE (match_id, model_version, as_of), 
	CHECK (prob_home >= 0 AND prob_home <= 1 AND prob_draw >= 0 AND prob_draw <= 1 AND prob_away >= 0 AND prob_away <= 1), 
	CHECK (abs(prob_home + prob_draw + prob_away - 1) < 0.000001), 
	CHECK (lambda_home > 0 AND lambda_away > 0), 
	FOREIGN KEY(match_id) REFERENCES matches (id)
);

CREATE INDEX ix_matches_kickoff_utc ON matches (kickoff_utc);
CREATE INDEX ix_matches_season ON matches (season);
CREATE INDEX ix_matches_stats_available_at ON matches (stats_available_at);
CREATE INDEX ix_player_availability_recorded_at ON player_availability (recorded_at);
CREATE INDEX ix_player_availability_season ON player_availability (season);
CREATE INDEX ix_player_gw_stats_season ON player_gw_stats (season);
CREATE INDEX ix_player_gw_stats_stats_available_at ON player_gw_stats (stats_available_at);
CREATE INDEX ix_player_gw_stats_team_id ON player_gw_stats (team_id);
CREATE INDEX ix_predictions_match_id ON predictions (match_id);