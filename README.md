# Async Data Gateway API

A production-ready asynchronous backend gateway built with **FastAPI**, **HTTPX**, **Pydantic v2**, and **Docker Compose**. Designed as a foundational microservice architecture for AI Agent & RAG backends.

## Architecture & Key Engineering Features

- **Async-First I/O**: Non-blocking upstream API calls powered by `httpx.AsyncClient` with strict timeout handling (`5.0s`) and explicit HTTP status verification (`raise_for_status()`).
- **Strict Data Validation**: Input payloads (`FetchRequest`) and filtered output schemas (`PostResponse`) enforced via Pydantic v2.
- **API Key Authentication**: Header-based security guard (`X-API-Key`) implemented cleanly with FastAPI Dependency Injection (`Depends`).
- **Graceful Error Handling**: Structured HTTP error responses (`401`, `404`, `502`, `504`) via `HTTPException` to prevent unhandled server crashes.
- **Production Containerization**:
  - Multi-layer cached `Dockerfile` running under a **non-root user (`appuser`)** following the principle of least privilege.
  - Orchestrated via `docker-compose.yml` with environment variable injection (`env_file`), persistent log volume mounting, and automated `/health` checks.

## Quick Start (Docker Compose)

1. **Clone the repository and configure environment variables**:
   ```bash
   cp .env.example .env
   # Edit .env and set your desired API_KEY
   ```

2. **Build and start the service**:
   ```bash
   docker compose up -d --build
   ```

3. **Verify health status & test endpoints**:
   - Check container health: `docker compose ps` (wait for `(healthy)` status)
   - Open interactive API docs: `http://localhost:8000/docs`
   - Pass `X-API-Key` header matching your `.env` file when testing `POST /fetch`.

4. **Stop and clean up**:
   ```bash
   docker compose down
   ```
