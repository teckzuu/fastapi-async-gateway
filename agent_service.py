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

    # Standard agent loop: allow up to 5 consecutive tool-call rounds until the model stops requesting tools.
    for _ in range(5):
        resp = await create_completion_with_retry(messages=messages, tools=TOOLS_SCHEMA, stream=False)
        msg = resp.choices[0].message

        # If the model no longer requests tools, break and stream the final answer.
        if not msg.tool_calls:
            break

        # Append the model's tool-call instructions to the conversation history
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

        # Execute every tool call in this round and append results back as tool messages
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

    # All tool results collected: force text generation with tool_choice="none" and stream the answer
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
