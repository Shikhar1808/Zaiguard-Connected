# ZaiGuard Dashboard

The operator dashboard: Next.js 15 · React 19 · TypeScript · Tailwind CSS 4 · TanStack Query ·
Apache ECharts · Radix UI. Design language after collectifparcelles.com — warm off-white, chamfered
shapes, thin rules, per-page colour themes — with a full dark mode.

## Run

```powershell
npm install
npm run build
$env:BACKEND_URL="http://127.0.0.1:8100"; npm start      # http://localhost:3000
```
or from the repo root: `python run_system.py --dashboard`.

`BACKEND_URL` (API proxy target) and `BACKEND_WS_PORT` (live WebSocket port) are read at
runtime — no rebuild needed to change them.

## Pages

| Route | What it is for |
|---|---|
| `/login` | sign in |
| `/` | overview: KPIs, last 24 h, latest alerts, how every event was decided |
| `/alerts`, `/alerts/[id]` | filterable list (URL-shareable, CSV) · evidence clip, decision context, confirm / dismiss (C / D) |
| `/cameras`, `/cameras/[id]` | live ~1 fps tiles, schedules, per-camera history |
| `/analytics` | activity, pipeline funnel (Sankey), operators, cameras, confidence & what-if, suppression |
| `/rules` | suppression rules (create / expire / delete for admins) |
| `/settings` | engine thresholds, tiers, zones, time-of-day; users (admins) |
| `/system` | health of every service, federated model freshness |
| `/about` | the project and its makers — edit `src/content/team.ts` |

CRITICAL alerts raise a banner and a chime (mute from the bell menu). The accessibility button
toggles reduced motion, wider spacing and higher contrast.

## Test

```powershell
npm run typecheck
npm test                 # Vitest: utilities, chart builders, API client, components, login
npm run e2e              # Playwright against a running stack (run_all_tests.py starts one)
```
