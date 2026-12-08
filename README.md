# gotti-visualize

Trading execution, strategy research and chart visualisation for the Gotti ecosystem.
It shares the MySQL `gotti` schema with `gotti-backend` and `stock-alchemist`, and is
normally run by the **root** `E:\repos\docker-compose.yml` (there is no compose file in
this repo).

## Entry points

| Entry point | What it is | Port | Compose service |
|---|---|---|---|
| `api.py` | FastAPI chart API: OHLCV, key levels, backtest simulation, risk calculator, Strategy Hub page (`/plots/strategies.html`), `/health` | 8000 | `gotti-visualize` |
| `kurisko_terminal_server.py` | **G Terminal**: multi-strategy behaviour-tree replay, historic backtests, live stream and Alpaca **paper** auto-trading (`static/kurisko_terminal/`), `/health` | 8506 | `g-terminal` |
| `services/live_news_trader_service.py` | 24/7 live/paper news trader daemon (Lumibot + Alpaca) | — | `live-news-trader` |
| `app_backtest.py` | Streamlit backtest runner (manual tool) | 8501 | — |
| `app_kurisko_engine.py` | Streamlit Kurisko Quad visualiser (manual tool) | 8501 | — |

Strategy code lives in `strategies/`; `strategy_engine_registry.py` adapts the 16
strategies shown in G Terminal into one causal bar-by-bar engine. (`strategies/signal_therory/`
is spelled that way in import paths; it is intentionally not renamed.)

## Configuration: the root `.env`

All config lives in **one** file, `E:\repos\.env` (key names in `E:\repos\.env.example`).
Do not create a `.env` in this repo.

- In Docker the root compose injects it (`env_file: ./.env`), sets `DB_HOST=mysql`, and
  maps `VISUALIZE_ALPACA_API_KEY/SECRET -> ALPACA_API_KEY/SECRET` and
  `VISUALIZE_GEMINI_MODEL -> GEMINI_MODEL`.
- On the host, `gotti_env.py` loads `$GOTTI_ENV_FILE` if set, otherwise the first `.env`
  found walking up from this repo (i.e. `E:\repos\.env`). It never overrides variables that
  are already set. Code prefers `VISUALIZE_ALPACA_API_KEY` over `ALPACA_API_KEY`.
- `DB_PASSWORD` has no default; a missing value is a clear startup/connection error.

Keys this repo needs: `DB_*`, `VISUALIZE_ALPACA_API_KEY/SECRET`, `TERMINAL_API_KEY`,
`INTERNAL_SERVICE_TOKEN`, plus the live trader's `ALPACA_KEY_LVL*`, `TELEGRAM_*` and `GEMINI_*`.

## Security

- **G Terminal**: every `/api/live/*` route needs header `X-API-Key: <TERMINAL_API_KEY>`.
  `/ws/live?auto_trade=true` needs the same key as the first WebSocket message
  `{"type": "auth", "api_key": "..."}` or as the `Sec-WebSocket-Protocol` value (never in the
  query string). If `TERMINAL_API_KEY` is unset these endpoints refuse every request. The web
  UI asks for the key once and keeps it in the browser's localStorage.
- **API**: `/db-data` needs `X-API-Key: <INTERNAL_SERVICE_TOKEN>`.
- CORS is limited to localhost origins (plus the team NordLayer gateway for the API).
- Compose binds every port to `${BIND_HOST:-127.0.0.1}`.

## Running

Docker (from `E:\repos`):

```powershell
docker compose up -d --build gotti-visualize g-terminal live-news-trader
docker compose logs -f g-terminal
```

The compose file mounts this repo at `/app` for all three services, logs at `/app/logs`
(g-terminal additionally reads saved trade logs from `/app/db_logs`).

Host (venv in this folder):

```powershell
.\venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8000
.\venv\Scripts\python.exe -m uvicorn kurisko_terminal_server:app --host 127.0.0.1 --port 8506
.\venv\Scripts\streamlit.exe run app_backtest.py
.\venv\Scripts\streamlit.exe run app_kurisko_engine.py
```

Do not start `services/live_news_trader_service.py` on the host while the
`live-news-trader` container is running: both would trade the same account.

## Install & test

```powershell
python -m venv venv
.\venv\Scripts\pip.exe install -r requirements.txt
.\venv\Scripts\python.exe -m pytest tests
```

`requirements.txt` is a pinned `pip freeze` (UTF-8) without Windows-only packages, so the
same file installs in the Linux Docker image.

## Fibonacci level columns

| Column | Fib level |
|---|---|
| fib_0 | 0% |
| fib_236 | 23.6% |
| fib_382 | 38.2% |
| fib_500 | 50% |
| fib_618 | 61.8% |
| fib_786 | 78.6% |
| fib_1000 | 100% |

Downtrend patterns: `fib_0` = low, `fib_1000` = high. Uptrend patterns: `fib_0` = high,
`fib_1000` = low.

## License

MIT, see [LICENSE](LICENSE).
