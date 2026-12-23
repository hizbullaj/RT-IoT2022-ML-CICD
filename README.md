# RT-IoT2022 Attack Classifier — ML + PHP API + Angular + Docker + CI/CD

Predicts the `Attack_type` (12 classes) of an IoT network flow with a LightGBM model trained on the RT-IoT2022 dataset (UCI id 942).

## Architecture
Browser → **nginx + Angular** (port 80) → `/api/*` → **PHP API** (port 8080) → **Flask ML service** (internal, port 5000)

## Run everything (one command)
```bash
cp .env.example .env
docker compose up -d --build
```
Open http://localhost (UI) or http://localhost:8080/health (PHP API). Stop with `docker compose down`.

## Tests
```bash
python -m pytest backend/tests -v      # Flask ML service
php php-api/tests/run.php              # PHP API
cd frontend && npm ci && npm run build # Angular
```

## CI (GitHub Actions)
`backend-ci.yml`, `frontend-ci.yml` run independently; `integration-e2e.yml` builds all containers and tests UI → PHP → Flask (quality gate). `deploy.yml` publishes the static UI to GitHub Pages.

## Model results (80/20 split, see `reports/`)
See `reports/phase4_comparison.csv`.
