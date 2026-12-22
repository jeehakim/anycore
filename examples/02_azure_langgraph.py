"""A LangGraph agent on Azure OpenAI.

LangGraph owns the control flow (model -> tools -> model); anycore supplies the
model through ``AnyCoreChatModel`` and keeps the conversation in its session
store. Replace ``AzureOpenAIProvider`` with any other provider and the graph is
untouched.

Prerequisites:
    pip install 'anycore[azure,langgraph]'
    export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
    export AZURE_OPENAI_DEPLOYMENT=<your chat model deployment name>
    export AZURE_OPENAI_API_KEY=...   # or omit it and run `az login` for keyless auth

Run:
    python examples/02_azure_langgraph.py
"""

from __future__ import annotations

import asyncio
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from anycore import AnyCore, Context
from anycore.adapters.langgraph import (
    AnyCoreChatModel,
    from_langchain_messages,
    to_langchain_messages,
)
from anycore.providers import AzureOpenAIProvider

SYSTEM_PROMPT = "You are a support agent for an online store. Look orders up before answering."

_ORDERS = {
    "A1001": {"status": "shipped", "eta_days": 2, "total": 59.90},
    "A1002": {"status": "processing", "eta_days": 5, "total": 120.00},
}


@tool
def lookup_order(order_id: str) -> dict[str, Any]:
    """Look up the status of an order by its id (for example "A1001")."""
    return _ORDERS.get(order_id.upper(), {"error": f"No order with id {order_id}"})


@tool
def refund_amount(total: float, percent: float) -> float:
    """Compute a partial refund: `percent` (0-100) of the order `total`."""
    return round(total * percent / 100, 2)


TOOLS = [lookup_order, refund_amount]

# Reads AZURE_OPENAI_ENDPOINT / AZURE_OPENAI_DEPLOYMENT / AZURE_OPENAI_API_KEY.
provider = AzureOpenAIProvider()


def build_graph(chat_model: AnyCoreChatModel) -> Any:
    """The classic LangGraph tool-calling loop."""
    model_with_tools = chat_model.bind_tools(TOOLS)

    async def call_model(state: MessagesState) -> dict[str, list[AIMessage]]:
        messages = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
        return {"messages": [await model_with_tools.ainvoke(messages)]}

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(TOOLS))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition)
    graph.add_edge("tools", "model")
    return graph.compile()


graph = build_graph(AnyCoreChatModel(provider=provider, model_options={"temperature": 0}))
app = AnyCore(model=provider, name="azure-langgraph-support")


@app.entrypoint
async def support_agent(payload: dict[str, str], context: Context) -> dict[str, Any]:
    """Run the graph with the session's history and persist the new turns."""
    history = to_langchain_messages(await context.session.history())
    state = await graph.ainvoke({"messages": [*history, ("user", payload["prompt"])]})

    new_messages = state["messages"][len(history) :]
    await context.session.add(*from_langchain_messages(new_messages))
    return {"result": state["messages"][-1].text, "steps": len(new_messages)}


async def main() -> None:
    session = "customer-42"
    for question in [
        "Where is my order A1001?",
        "It arrived damaged. What would a 30% refund on it be?",  # relies on session memory
    ]:
        print(f"\n> {question}")
        answer = await app.invoke({"prompt": question}, session_id=session)
        print(answer["result"])


if __name__ == "__main__":
    asyncio.run(main())
