"""A custom tool-calling agent on AWS Bedrock: tools, streaming and session memory.

No agent framework here: ``ReActAgent`` is anycore's small reference loop,
and the whole agent is plain Python.

Prerequisites:
    pip install 'anycore[aws]'
    AWS credentials with access to a Bedrock model (``aws configure`` / ``aws sso login``)

Run:
    python examples/01_bedrock_custom.py
    BEDROCK_MODEL_ID=us.amazon.nova-pro-v1:0 python examples/01_bedrock_custom.py

Serve it over HTTP instead (needs 'anycore[server]'):
    cd examples && anycore serve 01_bedrock_custom:app
    curl -N localhost:8080/invocations -d '{"prompt": "What should I wear in Seoul today?"}'
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from typing import Literal

from anycore import AnyCore, Context, tool
from anycore.adapters.react import ReActAgent
from anycore.providers import BedrockProvider

# Any Converse-capable model or inference profile id works here.
MODEL_ID = os.environ.get("BEDROCK_MODEL_ID", "global.anthropic.claude-sonnet-5")

SYSTEM_PROMPT = "You are a concise travel assistant. Use the tools for any factual lookup."

_FORECASTS = {
    "seoul": ("sunny", 24),
    "london": ("light rain", 14),
    "new york": ("cloudy", 19),
}


@tool
def get_weather(city: str, unit: Literal["celsius", "fahrenheit"] = "celsius") -> dict[str, object]:
    """Get today's weather for a city.

    Args:
        city: City name, for example "Seoul".
        unit: Temperature unit for the result.
    """
    conditions, celsius = _FORECASTS.get(city.lower(), ("unknown", 20))
    temperature = celsius if unit == "celsius" else round(celsius * 9 / 5 + 32)
    return {"city": city, "conditions": conditions, "temperature": temperature, "unit": unit}


@tool
def convert_currency(amount: float, rate: float) -> float:
    """Convert an amount of money using an exchange rate.

    Args:
        amount: The amount to convert.
        rate: Units of the target currency per unit of the source currency.
    """
    return round(amount * rate, 2)


app = AnyCore(model=BedrockProvider(model_id=MODEL_ID), name="bedrock-travel-agent")


@app.entrypoint
async def travel_agent(payload: dict[str, str], context: Context) -> AsyncIterator[str]:
    """Stream the agent's answer, running tools along the way."""
    agent = ReActAgent(
        model=context.model,
        tools=[get_weather, convert_currency],
        system=SYSTEM_PROMPT,
        max_tokens=1024,
    )
    history = await context.session.history()

    async for event in agent.stream(payload["prompt"], history=history):
        if event.type == "text":
            yield event.text
        elif event.type == "tool_call" and event.tool_call is not None:
            yield f"\n[calling {event.tool_call.name}({event.tool_call.arguments})]\n"
        elif event.type == "done" and event.result is not None:
            await context.session.add(*event.result.new_messages)


async def main() -> None:
    questions = [
        "What's the weather in Seoul, and what should I wear?",
        "Thanks. How does that compare with London?",  # relies on session memory
    ]
    for question in questions:
        print(f"\n> {question}")
        async for chunk in app.stream({"prompt": question}, session_id="trip-planning"):
            print(chunk, end="", flush=True)
        print()


if __name__ == "__main__":
    asyncio.run(main())
