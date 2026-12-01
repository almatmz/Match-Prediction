# Match Prediction ML

**PitchPulse** is a Premier League forecasting dashboard with pre-match probabilities, live scores, historical results, and model evaluation.

The match centre shows the **next two gameweeks**. Scores are polled from FPL once a minute during match windows; the page refreshes every 30 seconds. Match details, score probabilities, and SHAP explanations open when you select a match.

## Quick start

Requirements: Docker Desktop with Linux containers and Compose v2, an internet connection, and Python to generate the initial environment file. Python 3.12 is recommended.

Run these commands from the project directory:

```powershell
python scripts/setup_env.py
docker compose up -d --build
docker compose ps
```

The setup script creates a random database password and admin token. It preserves an existing `.env`. The API applies SQL migrations and seeds the team registry automatically.

| Service           | Address                            |
| ----------------- | ---------------------------------- |
| Dashboard         | http://127.0.0.1:3000              |
| API documentation | http://127.0.0.1:8000/docs         |
| API readiness     | http://127.0.0.1:8000/health/ready |
| PostgreSQL        | `127.0.0.1:DB_PORT`                |

Database name and user default to `pitchpulse`; read the password from `.env`. This installation uses `DB_PORT=5433`; the Compose default is 5432.

For an existing installation, the trained model and forecasts are already stored in Docker volumes. For a new installation, load the history, train, evaluate, and generate forecasts with:

```powershell
docker compose exec api python -m scripts.run_season --trials 40
```

The command reuses an existing active season model. Pass `--retrain` explicitly to create another model. This workflow can take time because it downloads historical data and runs chronological experiments.

## Using the dashboard

- **Matches:** the next two gameweeks, team search, live status, and pre-match probabilities. Select a card for the score matrix and explanations.
- **Results:** completed matches and saved forecasts. Retrospective forecasts are labelled explicitly.
- **Model quality:** accuracy, Log Loss, Brier Score, calibration, and comparisons. Additional diagnostics are expandable.
- **Data:** result distributions, goals, season trends, and source coverage.
- **About the model:** training periods, experiments, parameters, and limitations.

The application interface is in Russian. This README is in English.

`P1` means a home win, `X` a draw, and `P2` an away win. The largest probability determines the displayed favourite; the other outcomes still have nonzero probabilities.

## Automatic updates and live scores

Set `SCHEDULER_ENABLED=true` in `.env`, then apply the configuration:

```powershell
docker compose up -d api
```

- A lightweight server job polls FPL scores every minute around kickoff, during play, and after matches.
- The browser polls our API every 30 seconds. It pauses while the tab is hidden and reloads when the tab becomes visible.
- Analytics are refreshed separately every five minutes while their view is open.
- The full ETL runs hourly in match windows, including eight hours after kickoff. It updates history, forecasts for the two imminent rounds, and evaluation.
- LightGBM retraining and model promotion are explicit operations.

Live observations are stored in `fixture_live_states`, separately from completed results and model features. FPL's `started` flag determines live status; a match is not marked live merely because its scheduled kickoff has passed. `finished_provisional` is shown as a result awaiting confirmation. Observations older than three minutes are marked stale.

FPL may delay scores and match minutes. The dashboard is not a guaranteed real-time event feed. Live scores do not change the saved pre-match forecast.

To run the full update manually:

```powershell
docker compose exec api python -m src.cli refresh
```

## Data and the active model

The active `fpl-season-2026` profile uses real FPL fixture results and player histories from 2016/17 onward. Historical files come from [vaastav/Fantasy-Premier-League](https://github.com/vaastav/Fantasy-Premier-League). Current data come from the public FPL bootstrap, fixtures, and player-history endpoints.

Football-Data and Understat adapters are also included. Understat returned a maintenance page during validation on 28 November 2026. Its unavailable PPDA and xG are not fabricated. FPL xG is a separate feature family; it remains missing before those fields were available.

The active ensemble combines Dixon–Coles and calibrated LightGBM:

- **Dixon–Coles:** attack/defence strengths, home advantage, time decay, low-score correction, expected goals, a 6×6 score block, totals, and BTTS.
- **LightGBM:** 79 selected features covering Elo, shifted EWMA form, home/away history, rest, travel, and FPL player aggregates. Hyperparameters were searched with 40 Optuna trials; the selected calibrator is isotonic.
- **Blend:** approximately 83.6% Dixon–Coles and 16.4% calibrated LightGBM, selected using validation Log Loss.
- **SHAP:** probability contributions from the LightGBM component, with Dixon–Coles held fixed. Raw Tree SHAP values are stored separately from probability-point contributions.

Expected goals, the score matrix, and totals come from Dixon–Coles. Final 1X2 probabilities come from the selected model, so they need not equal the matrix's outcome sums. The 6×6 block is not renormalized; probability outside scores 0–5 is reported separately.

## Evaluation protocol

The read-only [ML audit](docs/ML_AUDIT.md) compares raw, sigmoid, isotonic, and temperature calibration using disjoint chronological calibration/blending/evaluation periods. It saves a selection decision before inspecting the previously reviewed test predictions and never promotes another model automatically:

```powershell
docker compose exec api python -m scripts.audit_model
```

The 1 December audit confirmed brittle zero-probability tails in the isolated isotonic component. Its rolling-validation winner did not pass the uncertainty gate, so the active serving version was retained. Reports, CSVs, and optional Matplotlib figures are saved under `artifacts/audits/`.

| Period          | Purpose                          |
| --------------- | -------------------------------- |
| 2016/17–2023/24 | LightGBM training: 3,040 matches |
| Aug–Nov 2024/25 | Hyperparameter tuning            |
| Dec–Feb 2024/25 | Probability calibration          |
| Mar–May 2024/25 | Algorithm and ensemble selection |
| 2025/26         | Separate test season             |
| 2026/27         | Ongoing deployment evaluation    |

Features use only results available before their cutoff. Elo is replayed chronologically; rolling statistics are shifted. The current fixture's goals, xG, and player statistics never enter its pre-match feature vector. Dixon–Coles adapts to already available historical results; this does not select hyperparameters using future outcomes.

Measured 2025/26 test results on 380 matches: **Log Loss 1.0306, Brier Score 0.6190, Accuracy 46.32%**. The original targets of Log Loss ≤0.96, Brier ≤0.58, and Accuracy 53–56% have not been reached. Brier is summed across the three outcomes, with a range of 0–2.

A separate draw-probability correction was fitted on the calibration block and rejected because it worsened later validation performance. Reproduce the audit with:

```powershell
docker compose exec api python -m scripts.validate_draws
```

Do not tune against an already inspected test set and continue describing it as fully unseen. Historical forecasts generated after a match are retrospective simulations, not evidence of advance publication.

## Testing

Run unit, API, temporal-invariance, and ML tests inside the API container:

```powershell
docker compose exec -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 api python -m pytest -q -m "not integration and not network"
```

The PostgreSQL integration test creates a random isolated schema, checks migrations/upserts/constraints, and removes that schema. This command reads credentials internally rather than placing the password in a shell argument:

```powershell
docker compose exec -e PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 api python -c "import os,pytest; from src.config import get_settings; os.environ['TEST_DATABASE_URL']=get_settings().db_url.render_as_string(hide_password=False); raise SystemExit(pytest.main(['-q','-m','integration']))"
```

Backend validation completed on 29 November 2026 with **47 unit/API tests and 1 PostgreSQL integration test passing**. Reports are in `docs/validation/`.

Frontend development requires Node.js 22.12+:

```powershell
cd frontend
npm ci
npm run typecheck
npm run build
npm run start
```

The Docker frontend build runs type checking and the production build automatically. Use `npm run dev` for local development. The frontend proxies allowed GET requests to `API_INTERNAL_URL`; the admin token is never sent to the browser.

Public-source contract checks are opt-in and may fail when an upstream service is unavailable:

```powershell
docker compose exec api python -m scripts.check_sources
```

## Where files and data live

| Location                     | Contents                                                        |
| ---------------------------- | --------------------------------------------------------------- |
| `src/config`                 | Runtime settings and canonical team mapping                     |
| `src/etl`                    | Downloads, schema checks, normalization, and retries            |
| `src/features`               | Point-in-time Elo, form, context, and squad features            |
| `src/models`                 | Training, calibration, predictions, explanations, and backtests |
| `src/api`                    | FastAPI endpoints and scheduled jobs                            |
| `frontend`                   | Next.js App Router, React, TypeScript, and Tailwind CSS         |
| `migrations`                 | Immutable PostgreSQL SQL migrations                             |
| `artifacts/models/<version>` | Local copies of `bundle.joblib` and the human-readable manifest |
| `artifacts/evaluations`      | Local evaluation reports and prediction CSVs                    |
| `artifacts/diagnostics`      | Draw validation audit                                           |
| `docs/validation`            | Saved validation results                                        |

The running stack uses the named volumes `pitchpulse_pgdata`, `pitchpulse_rawdata`, and `pitchpulse_artifacts`. Raw captures are stored at `/app/data` inside the API container with timestamps, source URLs, and SHA256 metadata. `bundle.joblib` is a binary Python model artifact, not a source file.

Copy raw captures to a visible project directory:

```powershell
docker compose cp api:/app/data ./data-export
```

The `.pitchpulse-upgrade-backups` directory contains previous source-file versions saved during updates. It is not used by the application.

## API and operations

Read endpoints include `/fixtures/match-centre`, `/fixtures/season`, `/fixtures/upcoming`, `/predictions/{match_id}`, `/analytics/evaluation`, `/analytics/eda`, `/analytics/draws`, `/analytics/predictions.csv`, `/metrics/backtest`, `/model`, and `/health/ready`.

`/fixtures/match-centre?season=2026-27&scope=upcoming` returns the two imminent rounds. Use `scope=results` for the archive. `POST /predict` and `POST /pipeline/refresh` require the `X-Admin-Token` header. Refresh returns a job ID; its status is available at `/pipeline/runs/{id}` with the same header. The internal `match_id` differs from the FPL fixture ID.

```powershell
docker compose logs --tail=100 api
docker compose logs --tail=100 frontend
docker compose exec db psql -U pitchpulse -d pitchpulse -c "SELECT season, count(*) FROM matches GROUP BY season ORDER BY season;"
docker compose stop
docker compose up -d
```

Normal restarts preserve data and models. `docker compose down -v` removes the named volumes and their contents. See [operations](docs/OPERATIONS.md) for backup and recovery.

## Python without Docker

Python 3.11+ is supported by the project; the dependency lock and container use Python 3.12. Keep Docker for PostgreSQL, then run:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
python scripts/setup_env.py
docker compose up -d db
.\.venv\Scripts\python.exe -m src.cli init
.\.venv\Scripts\python.exe -m src.cli serve --host 127.0.0.1
```

Use a second terminal for `cd frontend`, `npm ci`, and `npm run dev`. Set the local database port in your environment to match `DB_PORT` if it differs from 5432. The local frontend proxy defaults to `http://127.0.0.1:8000`. On Linux/macOS, use `.venv/bin/python`.

<details>
<summary>Optional four-source benchmark workflow</summary>

This is a separate profile requiring genuine Understat coverage. It is not needed for the active FPL-season dashboard. Season arguments are start years: `2025` means 2025/26.

```powershell
docker compose exec api python -m src.cli ingest --from-season 2014 --to-season 2025 --sources football-data
docker compose exec api python -m src.cli ingest --from-season 2016 --to-season 2025 --sources fpl
docker compose exec api python -m src.cli ingest --from-season 2014 --to-season 2025 --sources understat
docker compose exec api python -m src.cli features
docker compose exec api python -m src.cli train --profile benchmark --trials 40 --calibration sigmoid
docker compose exec api python -m src.cli backtest --version VERSION
docker compose exec api python -m src.cli promote --version VERSION
```

Replace `VERSION` with the ID printed by training. Training does not automatically activate this candidate. The benchmark checks 380 completed matches per season, xG/PPDA coverage of at least 95%, and FPL coverage from 2016/17. `--allow-incomplete` explicitly labels an incomplete-source experiment.

If Understat is unavailable, a verified soccerdata export can be imported:

```powershell
docker compose cp ./understat_export.csv api:/app/data/understat_export.csv
docker compose exec api python -m src.cli import-understat --file /app/data/understat_export.csv
```

The export must expose the genuine wide fields `season_id,date,home_team,away_team,home_xg,away_xg,home_ppda,away_ppda`. Optional fields include `home_np_xg,away_np_xg,home_deep_completions,away_deep_completions`. Joins validate club names, season, and fixture dates.

The separate legacy `train --profile live` command uses a newer chronological split. It cannot inherit the fixed benchmark's test metrics. Its forecasts can be generated with `predict-upcoming --days 7` after explicit promotion.

</details>

## Data limitations

- Rest days cover Premier League fixtures, not the complete cup or European calendar.
- Historical player files do not provide an archive of genuine pre-match injury snapshots. Current availability is stored with its observation time.
- Player and fixture IDs are season-scoped; end-of-season club assignments are not transferred into a player's past fixtures.
- Older Football-Data files without `Time` have date-level precision. Same-day results are excluded from those historical features.
- Backfilled availability times are conservative assumptions, not a complete archive of publication times or historical revisions.
- `B365H/D/A` are pre-closing prices; closing columns are `B365CH/CD/CA`. The existing market policy excludes unreliable Pinnacle data after the publisher's July 2025 notice. No market edge is displayed without a real usable odds snapshot.
- Dixon–Coles uses independent Poisson intensities with a low-score correction; it is not a shared-latent-component bivariate Poisson model.

Further documentation: [season workflow](docs/SEASON_2026.md), [data contracts](docs/DATA_CONTRACTS.md), [architecture](docs/ARCHITECTURE.md), [validation](docs/VALIDATION.md), and [operations](docs/OPERATIONS.md).
