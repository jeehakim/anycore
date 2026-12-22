"""A two-agent CrewAI crew on any cloud.

CrewAI owns roles, tasks and delegation; anycore supplies the model through
``AnyCoreLLM``, so the crew needs no LiteLLM model strings or per-provider
setup. Pick the cloud with AGENT_PROVIDER (default: bedrock).

Prerequisites:
    pip install 'anycore[crewai,aws]'      # or [crewai,azure] / [crewai,gcp]
    Credentials for the cloud you picked (see examples 01-03)

Run:
    python examples/05_crewai_adapter.py
    AGENT_PROVIDER=azure python examples/05_crewai_adapter.py
    AGENT_PROVIDER=vertex:gemini-3.5-flash python examples/05_crewai_adapter.py
"""

from __future__ import annotations

import asyncio
import os

from crewai import Agent, Crew, Process, Task
from crewai.tools import tool

from anycore import AnyCore, Context, get_provider
from anycore.adapters.crewai import AnyCoreLLM

PROVIDER = os.environ.get("AGENT_PROVIDER", "bedrock:global.anthropic.claude-sonnet-5")

_FACTS = {
    "anycore": "anycore is a small open-source runtime that runs one agent on AWS Bedrock, "
    "Azure OpenAI or Google Vertex AI, with adapters for LangGraph, Strands and CrewAI.",
}


@tool("knowledge_base")
def knowledge_base(topic: str) -> str:
    """Look up verified facts about a topic in the internal knowledge base."""
    return _FACTS.get(topic.lower().strip(), f"No entry for '{topic}'.")


def build_crew(llm: AnyCoreLLM, topic: str) -> Crew:
    researcher = Agent(
        role="Researcher",
        goal="Collect accurate facts about the topic",
        backstory="A careful analyst who only reports what the knowledge base confirms.",
        tools=[knowledge_base],
        llm=llm,
    )
    writer = Agent(
        role="Writer",
        goal="Turn research notes into crisp copy",
        backstory="A technical copywriter who never invents facts.",
        llm=llm,
    )
    research = Task(
        description=f"Find the key facts about '{topic}' using the knowledge base.",
        expected_output="Three bullet points of verified facts.",
        agent=researcher,
    )
    write = Task(
        description=f"Write a two-sentence product blurb about '{topic}' from the research notes.",
        expected_output="A two-sentence blurb.",
        agent=writer,
        context=[research],
    )
    return Crew(agents=[researcher, writer], tasks=[research, write], process=Process.sequential)


app = AnyCore(model=get_provider(PROVIDER), name="crewai-blurb-writer")


@app.entrypoint
async def blurb_writer(payload: dict[str, str], context: Context) -> dict[str, object]:
    """Run the crew and report its answer and token usage."""
    llm = AnyCoreLLM(context.model, temperature=0.3)
    result = await build_crew(llm, payload["topic"]).kickoff_async()
    return {"result": result.raw, "tokens": llm.get_token_usage_summary().total_tokens}


async def main() -> None:
    answer = await app.invoke({"topic": "anycore"})
    print(f"\n{answer['result']}\n({answer['tokens']} tokens)")


if __name__ == "__main__":
    asyncio.run(main())
