import logging
import os
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from security_guardrails import enforce_input_guardrails
from agent_service import stream_agent_response

# 1. 日志与环境变量配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("async-gateway")

app = FastAPI(
    title="Async AI & Data Gateway API",
    description="Production-ready FastAPI gateway with Tool Calling, SSE Streaming, and HTTPX.",
    version="1.1.0",
)

EXPECTED_API_KEY = os.getenv("API_KEY", "dev-default-key")

# 2. Depends 依赖注入鉴权
def verify_api_key(x_api_key: str = Header(..., description="API Key for authentication")):
    if x_api_key != EXPECTED_API_KEY:
        logger.warning("Unauthorized access attempt with invalid API Key")
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

# 3. Pydantic 请求与响应模型
class FetchRequest(BaseModel):
    post_id: int = Field(..., ge=1, le=100, description="Target post ID (1-100)")

class PostResponse(BaseModel):
    id: int
    title: str

class AgentChatRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)

# 4. 健康检查接口
@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.1.0"}

# 5. 外部公开数据抓取接口（HTTPX 异步）
@app.post("/fetch", response_model=PostResponse, dependencies=[Depends(verify_api_key)])
async def fetch_post(req: FetchRequest):
    domain = "https://typicode.com"
    url = f"https://{domain}/posts/{req.post_id}"
    logger.info(f"Fetching external post_id={req.post_id}")

    async with httpx.AsyncClient(timeout=5.0) as client:
        try:
            response = await client.get(url)
            response.raise_for_status()
            return response.json()
        except httpx.TimeoutException:
            raise HTTPException(status_code=504, detail="Upstream API timeout")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Post {req.post_id} not found")
            raise HTTPException(status_code=502, detail="Upstream API error")

# 6. 新增：带工具调用与重试机制的流式大模型接口
@app.post("/chat/stream", dependencies=[Depends(verify_api_key)])
async def chat_stream_endpoint(req: AgentChatRequest):
    safe_prompt = enforce_input_guardrails(req.prompt)  # 先过 OWASP + PDPA 安全门！
    return StreamingResponse(
        stream_agent_response(safe_prompt),
        media_type="text/event-stream",
    )