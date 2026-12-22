# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- A recorded terminal demo in the README, with the agent and recording script in `docs/demo/`.

## [0.1.0] - 2026-12-22

First public release.

### Added

- **Core**
  - `ModelProvider` protocol (`chat` and `stream`) and normalized `Message`, `ToolCall`,
    `ChatResponse`, `StreamEvent` and `Usage` types with JSON round-tripping.
  - `AnyCore` runtime with an `@entrypoint` decorator for async, sync and streaming
    (generator) handlers, plus `invoke()`, `stream()` and a per-request `Context`.
  - `SessionStore` protocol with `InMemorySessionStore`.
  - `@tool` decorator that derives a JSON schema from type hints and docstrings.
  - Unified error hierarchy (`ProviderError`, `RateLimitError`, `AuthenticationError`, ...).
- **Providers**
  - `BedrockProvider` (Converse and ConverseStream APIs).
  - `AzureOpenAIProvider` (API key and Microsoft Entra ID authentication).
  - `VertexAIProvider` (Vertex AI and the Gemini Developer API through `google-genai`).
  - `get_provider("<provider>:<model>")` for configuration-driven selection.
- **Adapters**
  - `AnyCoreChatModel` for LangGraph / LangChain.
  - `AnyCoreModel` for Strands Agents.
  - `AnyCoreLLM` for CrewAI.
  - `ReActAgent`, a minimal framework-free tool-calling loop.
- **Server and CLI**
  - Optional FastAPI server with `POST /invocations` (JSON or Server-Sent Events) and
    `GET /ping`.
  - `anycore serve` and `anycore invoke` commands.
- **Testing**
  - `anycore.testing.FakeProvider` for scripting model replies in offline tests.

[Unreleased]: https://github.com/jeehakim/anycore/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/jeehakim/anycore/releases/tag/v0.1.0
