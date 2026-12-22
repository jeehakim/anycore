"""A Strands agent on Google Vertex AI (Gemini).

Strands owns the agent loop, tools and callbacks; anycore supplies Gemini
through ``AnyCoreModel``. Replace ``VertexAIProvider`` with any other provider
and the agent is untouched.

Prerequisites:
    pip install 'anycore[gcp,strands]'
    gcloud auth application-default login
    export GOOGLE_CLOUD_PROJECT=<your project>
    export GOOGLE_CLOUD_LOCATION=global        # or a region such as us-central1

    No GCP project? Use the Gemini Developer API instead:
    export GEMINI_API_KEY=...

Run:
    python examples/03_vertex_strands.py
    VERTEX_MODEL=<another gemini model id> python examples/03_vertex_strands.py
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator

from strands import Agent, tool

from anycore import AnyCore, Context
from anycore.adapters.strands import AnyCoreModel
from anycore.providers import VertexAIProvider

MODEL = os.environ.get("VERTEX_MODEL", "gemini-3.5-flash")

SYSTEM_PROMPT = "You are a meticulous recipe assistant. Use the tools for conversions and scaling."

_GRAMS_PER_CUP = {"flour": 120, "sugar": 200, "butter": 227, "milk": 240}


@tool
def cups_to_grams(ingredient: str, cups: float) -> str:
    """Convert a volume in cups to grams for a common baking ingredient.

    Args:
        ingredient: One of flour, sugar, butter or milk.
        cups: The number of cups.
    """
    grams_per_cup = _GRAMS_PER_CUP.get(ingredient.lower())
    if grams_per_cup is None:
        return f"Unknown ingredient '{ingredient}'. Known: {', '.join(_GRAMS_PER_CUP)}."
    return f"{cups} cup(s) of {ingredient} is {round(cups * grams_per_cup)} g"


@tool
def scale_quantity(quantity: float, from_servings: int, to_servings: int) -> float:
    """Scale an ingredient quantity from one number of servings to another.

    Args:
        quantity: The original quantity.
        from_servings: Servings the recipe was written for.
        to_servings: Servings you want to make.
    """
    return round(quantity * to_servings / from_servings, 2)


app = AnyCore(
    # GEMINI_API_KEY switches to the Gemini Developer API; otherwise Vertex AI is used.
    model=VertexAIProvider(model=MODEL, api_key=os.environ.get("GEMINI_API_KEY")),
    name="vertex-strands-recipes",
)


@app.entrypoint
async def recipe_agent(payload: dict[str, str], context: Context) -> AsyncIterator[str]:
    """Stream the Strands agent's answer token by token."""
    agent = Agent(
        model=AnyCoreModel(context.model, temperature=0.2),
        tools=[cups_to_grams, scale_quantity],
        system_prompt=SYSTEM_PROMPT,
        callback_handler=None,  # we stream the output ourselves
    )
    async for event in agent.stream_async(payload["prompt"]):
        if "data" in event:
            yield event["data"]


async def main() -> None:
    question = (
        "My pancake recipe serves 4 and uses 1.5 cups of flour and 1 cup of milk. "
        "How many grams of each do I need to serve 10?"
    )
    print(f"> {question}\n")
    async for chunk in app.stream({"prompt": question}):
        print(chunk, end="", flush=True)
    print()


if __name__ == "__main__":
    asyncio.run(main())
