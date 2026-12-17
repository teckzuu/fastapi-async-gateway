"""Local portfolio launcher. Uses synthetic demo accounts and a persistent demo DB."""
import os
import secrets
import threading
import webbrowser
from pathlib import Path

import uvicorn
import identity


def main():
    bank = identity.BANK
    port = 8000 if bank else 8001
    os.environ.update(PYTHON_DOTENV_DISABLED="1", LLM_API_KEY="", POLICY_OFFLINE="1",
                      REFUND_MODE="mcp", TOOL_TIMEOUT="40", JWT_SECRET=secrets.token_urlsafe(48))
    os.environ["POLICY_DB" if bank else "REFUND_DB"] = str(Path(__file__).with_name("demo.sqlite3"))
    print("Local mock accounts for this session only. Use sample data only.")
    for role in identity.ROLES:
        password = secrets.token_urlsafe(12)
        name = "demo-" + role
        salt = secrets.token_hex(16)
        with identity.db() as run:
            run("""INSERT INTO accounts(service, username, role, salt, digest)
                VALUES (?,?,?,?,?) ON CONFLICT(service,username) DO UPDATE SET
                salt=excluded.salt,digest=excluded.digest,role=excluded.role""",
                (identity.SERVICE, name, role, salt, identity.digest(password, salt)))
        print(f"  {name}    {password}")
    print(f"Open http://127.0.0.1:{port} and use the credentials above. Stop with Ctrl+C.")
    if os.getenv("DEMO_BROWSER", "1") == "1":
        threading.Timer(2, webbrowser.open, args=[f"http://127.0.0.1:{port}"]).start()
    uvicorn.run("app:app" if bank else "review:app", host="127.0.0.1", port=port)


if __name__ == "__main__":
    main()
