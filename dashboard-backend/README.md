# ZaiGuard Dashboard Backend

FastAPI service between the operator dashboard and the rest of ZaiGuard.

```
browser ── Next.js (dashboard-frontend) ──/api──▶ this service :8100
                                                   ├─ Postgres  (engine tables, read · config tables, admin write)
                                                   ├─ alert engine :8000  (feedback, config reload, health)
                                                   ├─ Zaiguard-Prototype outputs/  (evidence clips, camera status)
                                                   └─ WebSocket /ws/events  (LISTEN on alert_log → live push)
```

## Run

```powershell
uv venv .venv --python 3.12; uv pip install --python .venv\Scripts\python.exe -r requirements.txt
copy .env.example .env            # set ADMIN_PASSWORD
.venv\Scripts\python -m uvicorn app.main:app --port 8100
```
or from the repo root: `python run_system.py --dashboard`. API docs: http://localhost:8100/docs

The first start creates the `dashboard` schema (users, audit log) and the admin account from
`.env`. Roles: **admin** (everything incl. engine settings, rules, users) and **operator**
(monitor, confirm / dismiss).

## Layout

| Module | Responsibility |
|---|---|
| `app/routers/auth.py` | sign-in (argon2 + signed httpOnly cookie, rate-limited), users |
| `app/routers/overview.py` | overview KPIs, cameras, pipeline registry, system health |
| `app/routers/alerts.py` | list / filter / detail / confirm & dismiss / CSV / evidence media |
| `app/routers/analytics.py` | summary, time series, heatmaps, funnel, operators, suppression, what-if |
| `app/routers/config.py` | engine thresholds, tiers, zones, time multipliers, similarity, rules |
| `app/realtime.py` | WebSocket hub: alert inserts/updates, camera status, health |
| `app/registry.py` | how each anomaly type is presented (unknown types still work) |
| `app/prototype.py` | read-only access to the prototype's config and outputs |

## Test

```powershell
.venv\Scripts\python -m pytest tests          # unit tests run anywhere
```
`tests/test_api.py` needs Postgres + a running alert engine; `python run_all_tests.py`
(repo root) provides both on isolated ports.
