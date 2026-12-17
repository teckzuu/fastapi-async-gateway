import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from fastapi.testclient import TestClient
from review import app
from refund_store import snapshot, transition


class ReviewTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        env = patch.dict(os.environ, REFUND_DB=temp.name + "/test.db",
                         REQUEST_KEY="submit", REVIEW_KEY="review")
        env.start()
        self.addCleanup(env.stop)
        self.api = TestClient(app)
        self.addCleanup(self.api.close)

    def post(self, action, key="review"):
        return self.api.post("/orders/SO-12345/" + action, headers={"X-Key": key})

    def test_mcp_and_decision(self):
        self.assertEqual(self.post("approved").status_code, 409)
        reply = self.post("request", "submit")
        self.assertEqual(reply.json(), {"state": "pending"})
        self.assertEqual(self.post("approved", "submit").status_code, 403)
        self.assertEqual(self.post("approved").json(), {"state": "approved"})
        self.assertEqual(self.post("approved").status_code, 200)
        self.assertEqual(self.post("rejected").status_code, 409)
        self.assertEqual(len(snapshot()[0]["events"]), 2)

    def test_concurrency(self):
        with ThreadPoolExecutor(4) as pool:
            list(pool.map(lambda _: transition("SO-12345", "pending"), range(8)))
        self.assertEqual(len(snapshot()[0]["events"]), 1)
        self.assertEqual(self.post("rejected").json(), {"state": "rejected"})
        self.assertEqual(transition("SO-12345", "pending"), "rejected")

    def test_closed_by_default(self):
        self.assertEqual(self.api.get("/orders").status_code, 403)
        self.assertEqual(self.post("request").status_code, 403)
        with patch.dict(os.environ, REVIEW_KEY="submit"):
            self.assertEqual(self.post("approved", "submit").status_code, 503)

    def test_graph_to_mcp(self):
        import asyncio
        with patch.dict(os.environ, PYTHON_DOTENV_DISABLED="1", LLM_API_KEY="",
                        REFUND_MODE="mcp", TOOL_TIMEOUT="40"):
            from langgraph_m1_state import build_graph, HumanMessage
            graph = build_graph()

            async def turn(prompt):
                return await graph.ainvoke(
                    {"messages": [HumanMessage(content=prompt)], "thread_id": "test"},
                    {"configurable": {"thread_id": "test"}},
                )

            result = asyncio.run(turn("Refund SO-67890"))
            self.assertEqual(result["refund_status"], "pending")
            self.assertIn("pending", result["messages"][-1].content)
            asyncio.run(turn("Check order SO-12345"))
            rows = snapshot()
            self.assertFalse(rows[0]["events"])
            self.assertEqual(rows[1]["events"][0]["state"], "pending")
