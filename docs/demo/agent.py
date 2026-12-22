import asyncio

from anycore import AnyCore, tool
from anycore.adapters.react import ReActAgent
from anycore.testing import FakeProvider


def scripted(conversation):
    """Offline stand-in for a model: call the tool, then answer with its result."""
    if conversation[-1].role == "tool":
        return f"{conversation[-1].content}. Pack light."
    return FakeProvider.tool_call("get_weather", {"city": "Seoul"})


# On a real cloud, this line becomes get_provider("bedrock:<model>") and so on.
app = AnyCore(model=FakeProvider(scripted))


@tool
def get_weather(city: str) -> str:
    """Get today's weather for a city."""
    return f"It is sunny and 24°C in {city}"


@app.entrypoint
async def agent(payload, context):
    react = ReActAgent(context.model, tools=[get_weather])
    async for event in react.stream(payload["prompt"]):
        if event.type == "tool_call":
            yield f"[tool] {event.tool_call.name}({event.tool_call.arguments})"
        elif event.type == "text":
            await asyncio.sleep(0.25)  # pace the offline model like a real one
            yield event.text
