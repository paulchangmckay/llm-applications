# viewer/

A read-only web page for browsing `audit.db`: every `ask` run and every evaluation.

## Run it

Two terminals, both from the Phase 2 folder.

Terminal 1, the API:

    source .venv/bin/activate
    python -m viewer.api

Terminal 2, the page (first time: `npm install`):

    cd viewer/web
    npm install
    npm run dev

Open http://localhost:5173. Refresh the page to see new runs.

## Files

| File | Job |
|---|---|
| `api.py` | Opens `audit.db` read-only and serves JSON on `127.0.0.1:8000`. GET only. |
| `web/src/App.jsx` | The Runs tab, run detail, and Evals tab. |
| `web/vite.config.js` | Sends `/api` calls from the page to the Python server. |

## Safe by design

- The database connection is read-only, so the viewer cannot change the log.
- The API listens on your machine only. The log holds your questions and full prompts.
