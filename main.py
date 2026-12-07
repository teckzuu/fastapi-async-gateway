import logging
import os
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

# 1. 规范日志配置
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("async-gateway")

app = FastAPI(
    title="Async Data Gateway API",
    description="Production-ready FastAPI service with HTTPX, Pydantic, and Docker.",
    version="1.0.0",
)

# 从环境变量加载 API Key
EXPECTED_API_KEY = os.getenv("API_KEY", "dev-default-key")

# 2. Depends 依赖注入：API Key 鉴权
def verify_api_key(x_api_key: str = Header(..., description="API Key for authentication")):
    if x_api_key != EXPECTED_API_KEY:
        logger.warning("Unauthorized access attempt with invalid API Key")
        raise HTTPException(status_code=401, detail="Invalid API Key")
    return x_api_key

# 3. Pydantic 请求体与响应体模型
class FetchRequest(BaseModel):
    post_id: int = Field(..., ge=1, le=100, description="Target post ID (1-100)")

class PostResponse(BaseModel):
    id: int
    title: str

# 4. 健康检查接口
@app.get("/health")
async def health_check():
    return {"status": "healthy", "version": "1.0.0"}


# 5. 核心异步抓取接口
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
            logger.error(f"Timeout when fetching post_id={req.post_id}")
            raise HTTPException(status_code=504, detail="Upstream API timeout")
        except httpx.HTTPStatusError as e:
            logger.error(f"HTTP error {e.response.status_code} for post_id={req.post_id}")
            if e.response.status_code == 404:
                raise HTTPException(status_code=404, detail=f"Post {req.post_id} not found")
            raise HTTPException(status_code=502, detail="Upstream API error")
