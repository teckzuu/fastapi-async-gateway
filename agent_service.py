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

def get_weather(city: str) -> str:
    weather_data = {
        "Malacca": "32°C, Sunny",
        "Kuala Lumpur": "29°C, Light Rain",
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

            return await client.chat.completions.create(**kwargs)

        except (AuthenticationError, BadRequestError, NotFoundError) as e:
            logger.error(f"Non-retryable error: {e}")
            raise
        except (RateLimitError, APITimeoutError, APIConnectionError, APIError) as e:
            if attempt == max_retries:
                raise
            wait_time = (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            await asyncio.sleep(wait_time)

async def stream_agent_response(user_prompt: str):
    messages = [
        {"role": "system", "content": "You are a helpful AI assistant."},
        {"role": "user", "content": user_prompt},
    ]

    # 【标准 Agent 循环】：最多允许模型连续调用 5 轮工具，直到它拿齐所有资料不再调用工具为止！
    for _ in range(5):
        resp = await create_completion_with_retry(messages=messages, tools=TOOLS_SCHEMA, stream=False)
        msg = resp.choices[0].message

        # 如果模型没有点菜（不再需要调用工具），跳出循环，准备流式输出最终回答！
        if not msg.tool_calls:
            break

        # 把模型的点菜指令追加进历史记录
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.function.name, "arguments": tc.function.arguments},
                }
                for tc in msg.tool_calls
            ],
        })

        # 执行这一轮的所有工具调用，并把结果回填
        for tool_call in msg.tool_calls:
            args = json.loads(tool_call.function.arguments)
            city = args.get("city", "")
            tool_result = get_weather(city=city)

            yield f"event: tool\ndata: {json.dumps({'city': city, 'result': tool_result})}\n\n"

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": tool_result,
            })

    # 拿齐所有城市天气后，传入 tools=TOOLS_SCHEMA 和 tool_choice="none"（或直接生成文本）流式吐出最终回答
    stream = await client.chat.completions.create(
        model=DEFAULT_MODEL,
        messages=messages,
        tools=TOOLS_SCHEMA,
        tool_choice="none",
        stream=True,
    )
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            word = chunk.choices[0].delta.content
            yield f"data: {json.dumps({'word': word}, ensure_ascii=False)}\n\n"

    yield "data: [DONE]\n\n"
