"""No network traffic. Exercise the SDK boundary and the HTTP allowlist."""
import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from review import app
import learn_mcp as learn


class LearnTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.enterContext(patch.dict(os.environ, LEARN_OFFLINE="0"))
        self.transport = self.enterContext(patch.object(learn, "streamable_http_client"))
        self.transport.return_value.__aenter__.return_value = (None, None, None)
        session = self.enterContext(patch.object(learn, "ClientSession"))
        self.sdk = session.return_value.__aenter__.return_value
        self.sdk.initialize = AsyncMock(return_value=SimpleNamespace(protocolVersion="test"))
        tool = SimpleNamespace(name=learn.SEARCH, inputSchema={"properties": {"query": {}}})
        self.sdk.list_tools = AsyncMock(return_value=SimpleNamespace(tools=[tool]))
        self.sdk.call_tool = AsyncMock(return_value=SimpleNamespace(
            isError=False, structuredContent={"results": [
                {"title": "Example", "contentUrl": "https://learn.microsoft.com/azure/"},
                {"title": "Bad", "contentUrl": "https://learn.microsoft.com.invalid/example"},
            ]}))

    def search(self, **values):
        return self.client.post("/docs-search", json={"topic": "Azure Functions", **values})

    def test_discovery_and_restricted_call(self):
        data = self.search().json()
        self.assertEqual(data["mode"], "live")
        self.assertEqual(len(data["results"]), 1)
        self.assertEqual(self.transport.call_args.args, ("https://learn.microsoft.com/api/mcp",))
        self.sdk.initialize.assert_awaited_once()
        self.sdk.list_tools.assert_awaited_once()
        self.sdk.call_tool.assert_awaited_once_with("microsoft_docs_search", {"query": "Azure Functions overview"})
        self.assertIn("completed", data["events"][-1]["message"])

    def test_rejects_custom_inputs(self):
        for values in ({"topic": "SO-12345"}, {"focus": "private"}, {"order": "SO-67890"},
                       {"url": "https://invalid.example"}, {"tool": "microsoft_docs_fetch"}):
            self.assertIn(self.search(**values).status_code, [400, 422])
        self.transport.assert_not_called()

    def test_missing_tool(self):
        self.sdk.list_tools.return_value = SimpleNamespace(tools=[])
        self.assertEqual(self.search().json()["mode"], "offline")
        self.sdk.call_tool.assert_not_awaited()

    def test_offline(self):
        self.assertEqual(self.search(offline=True).json()["mode"], "offline")
        with patch.dict(os.environ, LEARN_OFFLINE="1"):
            self.assertEqual(self.search().json()["mode"], "offline")
        self.transport.assert_not_called()

    def test_timeout(self):
        async def stall():
            await asyncio.sleep(10)
        self.sdk.initialize.side_effect = stall
        with patch.object(learn, "TIMEOUT", .05):
            data = self.search().json()
        self.assertEqual(data["mode"], "offline")
        self.assertIn("timed out", str(data["events"]))

    def test_tool_failure(self):
        self.sdk.call_tool.return_value = SimpleNamespace(isError=True)
        data = self.search().json()
        self.assertEqual(data["mode"], "offline")
        self.assertNotIn("completed", str(data["events"]))

    def test_connection_failure(self):
        self.sdk.initialize.side_effect = RuntimeError("private diagnostic")
        response = self.search()
        self.assertEqual(response.json()["mode"], "offline")
        self.assertNotIn("private diagnostic", response.text)
