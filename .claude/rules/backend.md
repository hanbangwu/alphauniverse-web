---
paths:
  - "server/main.py"
  - "server/responses.py"
  - "server/config.py"
  - "server/*/routes.py"
  - "server/login/password.py"
  - "modal_app.py"
---

# Backend

- The server only reads and never generates/modifies artifacts.
- Anything a request would otherwise load first is loaded in `lifespan`, except the Hugging Face dataset, text search's WeMM-Embedding and vectors, and a galaxy's agreement matrix, which load on first use.
- Every endpoint has a typed response: a pydantic model for JSON, or a `responses=` entry naming the content type for binary bodies, so the generated client can type it.
- A deliberate error is an `HTTPException` with a message.
- A change to a route or response model regenerates `web/openapi.json`, makes the smallest web app change that keeps `bun run check` passing, all in the same pull request.
- Constants the server uses come from `alphauniverse.config` when the library defines them; the server's own constants and artifacts live in `server/config.py`.
