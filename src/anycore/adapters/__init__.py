"""Thin adapters that plug a ``ModelProvider`` into popular agent frameworks.

Each adapter lives in its own module and imports its framework only when used:

- :mod:`anycore.adapters.react`: ``ReActAgent``, a dependency-free reference loop.
- :mod:`anycore.adapters.langgraph`: ``AnyCoreChatModel`` for LangGraph / LangChain.
- :mod:`anycore.adapters.strands`: ``AnyCoreModel`` for Strands Agents.
- :mod:`anycore.adapters.crewai`: ``AnyCoreLLM`` for CrewAI.

An adapter is a translation layer and nothing more: it converts messages and
tool schemas between the framework's format and anycore's, and forwards calls
to the provider. Agent behaviour stays entirely in the framework.
"""

from anycore.adapters.react import AgentEvent, AgentResult, ReActAgent

__all__ = ["AgentEvent", "AgentResult", "ReActAgent"]
