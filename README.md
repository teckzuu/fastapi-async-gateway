# Tool-Calling AI Agent Service

An asynchronous AI Agent backend built with **FastAPI**, **OpenAI SDK**, **Pydantic v2**, and **Docker Compose**. Features multi-turn tool calling (`get_weather`), real-time SSE streaming, API Key authentication, and non-root containerization.

## Security & PDPA Compliance Eval (`eval_guardrails.py`)
- **OWASP LLM01 Prompt Injection Block Rate**: `100.0% (2/2)` across EN/BM/ZH attack patterns
- **Benign Request False Positive Rate**: `0.0% (0/3)- **Malaysia PDPA Anonymization**: Automatically redacts MyKad/NRIC (`[MYKAD_REDACTED]`), MY phone numbers (`+60`/`01x`), and emails prior to cross-border LLM API calls.
