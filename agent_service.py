import asyncio
import json
import logging
import os
import random
from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AuthenticationError,
    AsyncOpenAI,
    BadRequestError,
    NotFoundError,
    RateLimitError,
)

load_dotenv()
logger = logging.getLogger("async-gateway.llm")

client = AsyncOpenAI(
    api_key=os.getenv("LLM_API_KEY"),
    base_url=os.getenv("LLM_BASE_URL"),
)
DEFAULT_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

# 1. 本地工具函数：查询城市天气
def get_weather(city: str) -> str:
    weather_data = {
        "Malacca": "32°C, Sunny",
        "Kuala Lumpur": "29°C, Light Rain",
        "Penang": "31°C, Partly Cloudy",
    }
    return weather_data.get(city, f"{city}: 28°C, Clear")

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get real-time weather for a given city.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name in English, e.g. Malacca"}
                },
                "required": ["city"],
            },
        },
    }
]

# 2. 带精准错误分类 + 指数退避加抖动（Exponential Backoff + Jitter）的 LLM 调用
async def create_completion_with_retry(messages: list, tools=None, stream: bool = False, max_retries: int = 3):
    for attempt in range(1, max_retries + 1):
        try:
            kwargs = {
                "model": DEFAULT_MODEL,
                "messages": messages,
                "temperature": 0.2,
                "timeout": 15.0,
            }
            if tools:
                kwargs["tools"] = tools
                kwargs["tool_choice"] = "auto"
            if stream:
                kwargs["stream"] = True
                kwargs["stream_options"] = {"include_usage": True}

            return await client.chat.completions.create(**kwargs)

        # ❌ 不可重试的硬错误：直接抛出，绝不浪费重试
        except (AuthenticationError, BadRequestError, NotFoundError) as e:
            logger.error(f"Non-retryable LLM error ({type(e).__name__}): {e}")
            raise

        # ✅ 可重试的临时故障：429 限流 / 5xx 服务端抖动 / 网络超时
        except (RateLimitError, APITimeoutError, APIConnectionError, APIError) as e:
            if attempt == max_retries:
                logger.error(f"Max retries ({max_retries}) reached. Failing request.")
                raise
            wait_time = (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            logger.warning(f"Retryable error ({type(e).__name__}), retrying in {wait_time:.2f}s (attempt {attempt}/{max_retries})")
            await asyncio.sleep(wait_time)

# 3. 完整闭环：先判断是否调用工具 -> 再将最终回答以 SSE 流式推给前端
async def stream_agent_response(user_prompt: str):
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant. Use tools when real-time weather is needed."},
        {"role": "user", "content": user_prompt},
    ]
    event_id = 0

    # 第一阶段：检测是否需要调用工具（非流式判断 tool_calls）
    first_resp = await create_completion_with_retry(messages=messages, tools=TOOLS_SCHEMA, stream=False)
    first_msg = first_resp.choices[0].message

    if first_msg.tool_calls:
        tool_call = first_msg.tool_calls[0]
        args = json.loads(tool_call.function.arguments)
        tool_result = get_weather(city=args.get("city", ""))

        # 通知前端正在执行工具
        event_id += 1
        yield f"id: {event_id}\nevent: tool\ndata: {json.dumps({'tool': 'get_weather', 'result': tool_result})}\n\n"

        messages.append(first_msg)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": tool_result,
        })

    # 第二阶段：流式生成最终回答（含断线重连 id 与末尾 usage 统计）
    stream = await create_completion_with_retry(messages=messages, stream=True)
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            event_id += 1
            word = chunk.choices[0].delta.content
            yield f"id: {event_id}\ndata: {json.dumps({'word': word}, ensure_ascii=False)}\n\n"

        if chunk.usage:
            usage_data = {
                "prompt_tokens": chunk.usage.prompt_tokens,
                "completion_tokens": chunk.usage.completion_tokens,
                "total_tokens": chunk.usage.total_tokens,
            }
            yield f"event: usage\ndata: {json.dumps(usage_data)}\n\n"

    yield "data: [DONE]\n\n"
