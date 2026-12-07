# F1 Strategy Simulator

An initial full-stack starter for the AI-powered Formula 1 strategy project. It contains a tire and pit-stop strategy optimizer, a seeded lap-by-lap race simulator, a responsive Angular dashboard, and persistence for simulation results.

## Important model boundary

The strategy optimizer and race replay remain a prototype, not a source of real race predictions. Tire pace, degradation, uncertainty, car pace deltas, and default race conditions are illustrative assumptions. Results are marked **simulated** in the API and interface. Historical records are stored and displayed separately with their source and historical classification; they do not silently change the illustrative model coefficients.

The separate next-lap estimator is trained from measured lap history with CatBoost. It uses only laps before the target lap, excludes driver and event identifiers, chooses its iteration count from rolling whole-season folds, and keeps the complete latest season as a final holdout. It must beat simple previous-lap and rolling-mean baselines on both checks before the app enables predictions. Treat it as an experiment: older seasons and different circuits can behave differently, and the strategy optimizer does not yet consume these predictions.

The optimizer evaluates dry-race plans using a bounded dynamic program. It requires a change between at least two available compounds. The race simulator adds seeded lap variation and optional Safety Car and rain laps. A Safety Car and rain event are user-selected scenario inputs, not historical probabilities.

## Project layout

    backend/
      app/
        api.py                  Strategy and simulation endpoints
        data_api.py             Historical data endpoints
        model_api.py            Lap-time model training and prediction endpoints
        db.py                   SQLAlchemy engine and sessions
        models.py               Simulation and imported historical tables
        schemas.py              Validated API contracts
        services/
          lap_time_model.py     GPU-capable measured-lap training and prediction
          strategy_optimizer.py Tire and pit-window optimizer
          race_simulator.py     Seeded lap-by-lap simulation
          archive_importer.py   Safe RaceData-compatible ZIP/CSV importer
          provider_sources.py   FastF1 and OpenF1 connectors
    frontend/
      src/app/
        app.component.*          Dashboard shell and section coordination
        components/
          strategy-workbench/    Race assumptions and optimizer results
          race-replay/           Lap chart and replay controls
          historical-data/       RaceData, OpenF1, and FastF1 browser/imports
          lap-time-model/       Model status, training, and next-lap predictions
          saved-simulations/     Stored race list and selection
          page-intro/            Page heading, notice, and error banner
          sidebar/ topbar/ page-footer/
                                Shared dashboard frame

## Run locally on Windows

Use Python 3.11 or newer and Node.js 20.19+, 22.12+, or 24+. Angular 21 supports these Node.js lines; the checked-in package manifest uses Angular 21 and TypeScript 5.9. Backend requirements include FastF1. ZIP upload uses a bounded raw request body and does not need a multipart package.

Start the API in one PowerShell window:

    cd backend
    py -3 -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python -m pip install -r requirements.txt
    python -m uvicorn app.main:app --reload --port 8000

The backend reads `backend/.env` automatically. Copy `backend/.env.example` to `backend/.env` on a new checkout. The default `F1_MODEL_DEVICE=GPU` uses CatBoost's CUDA-enabled Windows build when an NVIDIA GPU is available. The training panel reports a clear setup error if the GPU is unavailable; set `F1_MODEL_DEVICE=CPU` only to opt into CPU training. CatBoost's [GPU installation requirements](https://catboost.ai/docs/en/installation/cli-installation-binaries) list Windows support and the NVIDIA driver requirement.

By default, the API stores results in backend/f1_simulator.db using SQLite. To use PostgreSQL instead, set DATABASE_URL before starting the API:

    $env:DATABASE_URL = "postgresql+psycopg://postgres:postgres@localhost:5432/f1_simulator"

Start the Angular app in a second PowerShell window:

    cd frontend
    npm install
    npm start

Open http://127.0.0.1:4200. The API's interactive documentation is at http://127.0.0.1:8000/docs.

## API

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | /api/health | Check that the API is responding |
| GET | /api/meta | Read model labels and input limits |
| POST | /api/strategy/optimize | Rank legal dry-race tire and pit plans |
| POST | /api/races/simulate | Simulate and persist a race |
| GET | /api/races/history | List recent saved simulations |
| GET | /api/races/{simulation_id} | Load a saved race replay |
| GET | /api/data/sources | List data-source descriptions and latest imports |
| POST | /api/data/archive/import | Import supported RaceData CSV tables from a ZIP |
| GET | /api/data/archive/races | Browse imported historical races |
| GET | /api/data/archive/races/{race_id} | Read a historical result, lap-time, and pit-stop view |
| GET | /api/data/openf1/sessions?year=2024 | List public historical OpenF1 sessions (2023 onward) |
| POST | /api/data/openf1/sessions/{session_key}/import | Import OpenF1 session laps and tire stints |
| GET | /api/data/fastf1/schedule?year=2024 | List FastF1 session choices (2018 onward) |
| POST | /api/data/fastf1/import | Import FastF1 measured session laps |
| GET | /api/data/sessions | List imported FastF1/OpenF1 sessions |
| GET | /api/data/sessions/{id} | Read imported provider lap records |
| GET | /api/model/status | Read model, GPU, data coverage, and validation status |
| POST | /api/model/train | Cache forecast-safe weather, then train and validate the next-lap estimator |
| POST | /api/model/predict | Estimate the next lap from weather, tire, lap-progress, and recent-pace inputs |
| GET | /api/weather/locations?q=... | Search locations through Open-Meteo Geocoding |
| GET | /api/weather/conditions | Read forecast-safe or observed-only daily conditions from Open-Meteo |
| POST | /api/weather/races/enrich | Cache Open-Meteo forecasts for a bounded page of RaceData races |

The API validates race distance, stop counts, stint lengths, event laps, and competitor count. Inputs are deliberately bounded because simulation endpoints run synchronously in this starter.

## Current scope and next work

The dashboard supports model inputs, compound selection, strategy comparison, optional event laps, race simulation, lap-time charts, replay controls, and saved-run history. The Historical Data section can import the supplied archive, browse races and results, fetch public OpenF1 history, or load FastF1 sessions. The database stores simulation results and imported historical records in separate relational tables. The Model section trains on RaceData lap sequences from 2018 onward plus imported FastF1/OpenF1 laps; the archive has no tire fields, so provider data adds compound and tire-age context where available. Open-Meteo supplies circuit-day forecasts. Historical weather observations are displayed for context but excluded from model inputs; training uses only forecasts archived with a fixed 24-hour lead and reports their coverage. Training excludes driver/event IDs, predicts the change from the previous lap, uses rolling whole-season validation to choose iteration count, keeps the latest season untouched for final validation, compares against previous-lap and rolling-three-lap baselines, and caps usable examples at 600,000. Predictions stay disabled unless forecast coverage is sufficient and the model beats the best simple baseline in both checks. Model files and metadata are stored under the ignored `backend/artifacts/` directory, so each checkout can train its own model.

The archive importer currently loads seven tables: circuits, constructors, drivers, races, results, lap times, and pit stops. It ignores other CSVs in the ZIP. The import is limited to 32 MB compressed and 300 MB expanded; known CSV paths are read in place without extracting archive members. Historical archive lap times do not include tire compounds. FastF1 and OpenF1 provide session-level lap and tire data where available. OpenF1 requests are throttled below its public free-tier request limit. FastF1's recent data may require an active F1TV Access, Pro, or Premium account; configure authentication on the API host using FastF1's supported methods, never in the frontend.

The model currently predicts one next lap from a selected recorded-lap checkpoint; it is not a live timing feed or a full race-outcome predictor. The current strategy optimizer still uses illustrative tire coefficients. Season-specific sporting rules, real competitor strategies, live timing, mechanical failures, traffic/overtaking, background training jobs, and database migrations remain future work. Tables are created on API startup.

This development app has no authentication or per-user access controls. Keep it bound to localhost until those controls, production settings, and database migrations are added.
