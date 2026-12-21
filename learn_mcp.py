"""Read-only Microsoft Learn search. No access to the order or account stores."""
import asyncio
import json
import os
from time import monotonic
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, HTTPException
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from pydantic import BaseModel, ConfigDict

router = APIRouter()
ENDPOINT = "https://learn.microsoft.com/api/mcp"
SEARCH = "microsoft_docs_search"
TIMEOUT = 18
# Public search vocabulary and offline bookmarks. Never forward raw user input.
TOPICS = {
    "Azure Functions": "azure/azure-functions/functions-overview",
    "Azure App Service": "azure/app-service/overview",
    "Azure Database for PostgreSQL": "azure/postgresql/",
    "Azure OpenAI": "azure/ai-services/openai/overview",
    "Azure AI Search": "azure/search/search-what-is-azure-search",
    "Azure Blob Storage": "azure/storage/blobs/storage-blobs-introduction",
    "Microsoft Entra ID": "entra/fundamentals/whatis",
    "Azure Key Vault": "azure/key-vault/general/overview",
    "Azure Container Apps": "azure/container-apps/overview",
    "Microsoft Graph": "graph/overview",
    "Power Automate": "power-automate/",
    "SQL Server": "sql/sql-server/",
}
FOCUS = ("overview", "Python quickstart", "authentication", "REST API",
         "deployment", "managed identity", "troubleshooting", "security best practices")


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    topic: str
    focus: str = "overview"
    offline: bool = False


@router.get("/docs-search/options")
def options():
    return {"topics": list(TOPICS), "focus": FOCUS}


def sources(result):
    if result.isError:
        raise ValueError("Tool error")
    data = result.structuredContent
    if data is None:
        data = json.loads(result.content[0].text)
    rows = []
    for item in data["results"]:
        url = item.get("contentUrl", "")
        parts = urlsplit(url)
        if parts.scheme != "https" or parts.netloc != "learn.microsoft.com":
            continue
        rows.append({"title": item["title"][:180], "url": url,
                     "excerpt": " ".join(item.get("content", "").split())[:280]})
        if len(rows) == 5:
            break
    return rows


async def remote(query, mark):
    async with httpx.AsyncClient(timeout=12, follow_redirects=False, trust_env=False) as client:
        async with streamable_http_client(ENDPOINT, http_client=client) as (reader, writer, _):
            async with ClientSession(reader, writer) as session:
                info = await session.initialize()
                mark(f"Initialized MCP session · {info.protocolVersion}")
                tools = (await session.list_tools()).tools
                mark(f"Discovered {len(tools)} tools")
                if not any(t.name == SEARCH and "query" in t.inputSchema.get("properties", {})
                           for t in tools):
                    raise ValueError("Search tool unavailable")
                mark(f"Calling {SEARCH}")
                rows = sources(await session.call_tool(SEARCH, {"query": query}))
                mark(f"Search completed · {len(rows)} sources displayed")
                return rows


@router.post("/docs-search")
async def search(request: SearchRequest):
    if request.topic not in TOPICS or request.focus not in FOCUS:
        raise HTTPException(400, "Choose a listed topic and focus.")
    query = f"{request.topic} {request.focus}"
    events = []
    start = monotonic()

    def mark(message):
        events.append({"ms": round((monotonic() - start) * 1000), "message": message})

    if request.offline or os.getenv("LEARN_OFFLINE") == "1":
        mark("Offline selected · no network request")
    else:
        mark("Connecting to Microsoft Learn · Streamable HTTP")
        try:
            async with asyncio.timeout(TIMEOUT):
                rows = await remote(query, mark)
            return {"mode": "live", "events": events, "results": rows}
        except TimeoutError:
            mark("Search timed out")
        except Exception:
            # SDK transports may wrap network and protocol errors in ExceptionGroup.
            mark("Microsoft Learn unavailable or returned an invalid response")
    mark("Showing local bookmark · no live results")
    return {"mode": "offline", "events": events, "results": [{
        "title": request.topic + " documentation",
        "url": "https://learn.microsoft.com/en-us/" + TOPICS[request.topic],
        "excerpt": "Saved overview link. Opening Microsoft Learn requires internet access.",
    }]}
