"""Quickstart: a streaming agent with memory, no cloud account required.

This runs entirely offline with ``FakeProvider``, a scripted stand-in for a real
model. Swap it for ``BedrockProvider``, ``AzureOpenAIProvider`` or
``VertexAIProvider`` and nothing else in this file changes.

Run:
    pip install anycore
    python examples/00_quickstart.py
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from anycore import AnyCore, Context, Message
from anycore.testing import FakeProvider

app = AnyCore(model=FakeProvider(), name="quickstart")


@app.entrypoint
async def agent(payload: dict[str, str], context: Context) -> AsyncIterator[str]:
    """Stream the model's answer and remember the conversation."""
    history = await context.session.history()
    user = Message.user(payload["prompt"])

    async for event in context.model.stream([*history, user], system="Be concise."):
        if event.type == "text":
            yield event.text
        elif event.type == "done" and event.response is not None:
            await context.session.add(user, event.response.message)


async def main() -> None:
    # Stream chunks as they are produced...
    async for chunk in app.stream({"prompt": "Hello, anycore!"}, session_id="demo"):
        print(chunk, end="", flush=True)
    print()

    # ...or just get the final result. Same session, so history carries over.
    print(await app.invoke({"prompt": "And hello again."}, session_id="demo"))
    print(f"Messages remembered: {len(await app.session_store.get('demo'))}")


if __name__ == "__main__":
    asyncio.run(main())
