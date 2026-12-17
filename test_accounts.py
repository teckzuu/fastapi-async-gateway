import os
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import identity

if identity.BANK:
    from app import app
else:
    from review import app


class AccountTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        path = os.getenv("TEST_POSTGRES") or temp.name + "/demo.db"
        settings = patch.dict(os.environ, JWT_SECRET="test-secret-" * 4,
                              POLICY_DB=path, REFUND_DB=path, POLICY_OFFLINE="1",
                              PYTHON_DOTENV_DISABLED="1", LLM_API_KEY="", REFUND_MODE="mcp")
        settings.start()
        self.addCleanup(settings.stop)
        self.client = self.enterContext(TestClient(app))

    def login(self, index):
        name = identity.ROLES[index]
        data = {"username": name, "password": "example-only-1234"}
        identity.create(name, name, data["password"])
        response = self.client.post("/api/login", json=data)
        self.assertEqual(response.status_code, 200)
        return {"Authorization": "Bearer " + response.json()["token"]}

    def test_invalid(self):
        r = self.client.post("/api/login", json={"username": "invalid", "password": "wrong-password"})
        self.assertEqual(r.status_code, 401)
        path = "/api/history" if identity.BANK else "/orders"
        self.assertEqual(self.client.get(path, headers={"Authorization": "Bearer broken"}).status_code, 401)

    def test_workflow(self):
        first, second = self.login(0), self.login(1)
        c = self.client
        if identity.BANK:
            doc = {"title": "test.md", "body": "Project Marble has an internal review deadline."}
            for headers, code in [(first, 403), (second, 200), (second, 409)]:
                self.assertEqual(c.post("/api/documents", headers=headers, json=doc).status_code, code)
            payload = {"query": "Marble", "collection": "staff"}
            self.assertEqual(c.post("/api/ask", headers=first, json=payload).status_code, 403)
            answer = c.post("/api/ask", headers=second, json=payload).json()
            self.assertIn("Marble", answer["answer"])
            self.assertEqual(c.get("/api/history", headers=first).json(), [])
            self.assertEqual(c.get("/api/history", headers=second).json(), [answer])
            c.delete("/api/history", headers=second)
            self.assertEqual(c.get("/api/history", headers=second).json(), [])
        else:
            base = "/orders/SO-67890/"
            self.assertEqual(c.post(base+"request", headers=second).status_code, 403)
            self.assertEqual(c.post(base+"request", headers=first).json(), {"state": "pending"})
            self.assertEqual(c.post(base+"approved", headers=first).status_code, 403)
            self.assertEqual(c.post(base+"approved", headers=second).status_code, 200)
            trace = c.get("/orders", headers=second).json()[1]["trace"]
            self.assertIn("MCP · tools discovered", [r["step"] for r in trace])
            self.assertEqual(trace[-1]["actor"], "reviewer")
