# Architecture

anycore is deliberately small: about 4,000 lines, of which the dependency-free core is roughly
1,200. This document explains how the pieces fit together, why they are shaped the way they
are, and how to extend each one.

- [The three layers](#the-three-layers)
- [Request lifecycle](#request-lifecycle)
- [Design decisions](#design-decisions)
- [Extending anycore](#extending-anycore)
- [What is intentionally left out](#what-is-intentionally-left-out)

## The three layers

```
┌───────────────────────────────────────────────────────────────────────────┐
│  Your agent                                                               │
│  LangGraph  ·  Strands  ·  CrewAI  ·  plain Python (ReActAgent)           │
└───────────────┬───────────────────────────────────────────────────────────┘
                │  adapters/  translate framework model interface <-> ModelProvider
┌───────────────▼───────────────────────────────────────────────────────────┐
│  Runtime (core/runtime.py, core/server.py, cli.py)                        │
│  @entrypoint · Context · Session · invoke() / stream() · HTTP · CLI       │
├───────────────────────────────────────────────────────────────────────────┤
│  Contracts (core/model.py, core/types.py, core/tools.py, core/session.py) │
│  ModelProvider · Message · ToolCall · ChatResponse · StreamEvent · Tool   │
│  SessionStore                                                             │
└───────────────┬───────────────────────────────────────────────────────────┘
                │  providers/  translate ModelProvider <-> one cloud's API
┌───────────────▼───────────────────────────────────────────────────────────┐
│  BedrockProvider      AzureOpenAIProvider      VertexAIProvider      ...  │
│  boto3 Converse       openai SDK               google-genai SDK           │
└───────────────────────────────────────────────────────────────────────────┘
```

| Package | Responsibility | Depends on |
|---|---|---|
| `anycore.core` | Types, protocols, runtime, HTTP server | standard library (FastAPI only for the server) |
| `anycore.providers` | One module per cloud | `core` + that cloud's SDK |
| `anycore.adapters` | One module per framework | `core` + that framework |
| `anycore.testing` | `FakeProvider` for offline tests | `core` |

The dependency arrows only point inward. Providers know nothing about frameworks, adapters know
nothing about clouds, and `core` knows about neither. That is what makes the grid of
"N frameworks × M clouds" cost N + M integrations instead of N × M.

## Request lifecycle

What happens on `POST /invocations` (or `await app.invoke(...)`, which skips step 1):

1. **Server** (`core/server.py`) parses the JSON body into `payload` and resolves the session id
   from the `X-Session-Id` header, the body's `session_id` field, or a new UUID.
2. **Runtime** (`AnyCore.new_context`) builds a `Context`: the model provider, a `Session`
   handle bound to the session store, a request id and any metadata.
3. **Dispatch** (`AnyCore.dispatch`) calls your entrypoint with `(payload)` or
   `(payload, context)`, whichever its signature accepts. Sync handlers run in a worker thread.
4. **Your handler** calls `context.model` directly or hands it to a framework through an adapter.
5. **Provider** converts normalized messages and tools into the cloud's request, calls the SDK
   and converts the response (or each stream chunk) back.
6. **Result**: a returned value becomes a JSON response; an async or sync generator becomes a
   stream of Server-Sent Events, one `data: <json>` frame per yielded chunk. The server waits
   for the first chunk before it sends the `200`, so a failure before any output (bad
   credentials, throttling) still gets a real status code; a failure after that arrives as an
   `event: error` frame.

## Design decisions

### 1. A protocol, not a base class

`ModelProvider` is a `typing.Protocol` with two methods, `chat` and `stream`. Anything with
those methods is a provider: no inheritance, no registration, no plugin system. This keeps
third-party providers decoupled from anycore's release cycle and makes test doubles trivial
(`FakeProvider` is about 150 lines).

Two methods rather than one, because non-streaming and streaming calls are different endpoints
on every cloud, and synthesizing one from the other hides real behavior (usage accounting,
time to first token, error timing).

### 2. A zero-dependency core with stdlib dataclasses

`pip install anycore` installs nothing else. `Message`, `ToolCall`, `ChatResponse` and friends
are frozen, slotted dataclasses with explicit `to_dict` / `from_dict`.

Pydantic would have saved some serialization code, but it would also have made the core's
import time, version constraints and upgrade cadence everyone's problem, including users whose
framework pins a different Pydantic. Cloud SDKs and frameworks are optional extras that are
imported lazily, so importing `anycore` never imports `boto3`, `openai` or `google.genai`. A
test (`tests/providers/test_registry.py`) enforces this in a subprocess.

### 3. Normalize the 90%, pass through the rest

The normalized surface is intentionally narrow: text, tool calls, tool results, a system prompt,
four inference settings, token usage and a small set of stop reasons. These are the things an
agent loop needs, and they exist on every provider.

Everything else goes through `**extra`, which is merged into the native request unchanged:
`guardrailConfig` on Bedrock, `response_format` on Azure OpenAI, `thinking_config` on Gemini.
`ChatResponse.raw` holds the provider's untouched response. You never have to wait for anycore
to "support" a provider feature, and anycore does not have to model every feature of every API.

### 4. Provider quirks stay inside the provider

Each cloud has rules the others do not, and each is handled where it belongs:

- **Bedrock** requires strictly alternating user/assistant turns and tool results inside user
  turns, so the provider merges consecutive same-role messages. boto3 is synchronous, so calls
  run in a worker thread and the event stream is consumed one item per thread hop.
- **Azure OpenAI** streams tool calls as indexed fragments, which the provider assembles; it
  supports API keys and keyless Microsoft Entra ID with one code path.
- **Gemini** identifies tool calls by name and order rather than id, and attaches opaque
  *thought signatures* that must be sent back verbatim. The provider generates ids and carries
  signatures in `ToolCall.extra`, which every adapter round-trips.

`ToolCall.extra` is the general escape hatch for this: opaque, JSON-safe, provider-owned
metadata that survives sessions and framework conversions.

### 5. One error hierarchy

Every SDK failure is translated into `ProviderError` or a subclass (`AuthenticationError`,
`RateLimitError`, `InvalidRequestError`, `ModelNotFoundError`, `ProviderUnavailableError`) with
`provider`, `status_code` and `retryable` attributes. The original exception is preserved as
`__cause__`. Messages aim to say what to do next, for example which environment variable is
missing, or that a Bedrock model needs an inference profile id.

Those messages are for the developer. Over HTTP, callers get only the error type, a status code
and a request id, and the detail goes to the server log, because cloud error text routinely
contains account ids and role names.

Retries are *not* built in. The SDKs already retry transient failures, and retry policy is an
application decision; `retryable` gives you what you need to build one.

### 6. No default models

Model ids are account-specific, region-specific and short-lived. A library default would be
wrong for most users and stale within months, so providers require a model from the constructor
or an environment variable (`BEDROCK_MODEL_ID`, `AZURE_OPENAI_DEPLOYMENT`, `VERTEX_MODEL`) and
raise a clear `ConfigurationError` otherwise.

### 7. The entrypoint is just a function

An entrypoint takes `(payload)` or `(payload, context)` and may be an async function, a sync
function, an async generator or a sync generator. Returning a value means a single response;
yielding means streaming. There is no request/response class to learn, and the payload is
whatever JSON the caller sent.

`Context` is an immutable dataclass rather than a set of globals, so handlers are easy to test:
build a context with `app.new_context(...)` or just call `app.invoke(...)` with a `FakeProvider`.

### 8. Sessions are a three-method protocol

`SessionStore` is `get`, `append` and `clear`, all async. `append` (rather than "save the whole
list") maps naturally onto append-only backends such as Redis lists, DynamoDB items or SQL rows,
and avoids read-modify-write races between concurrent requests in the same session.

The runtime never writes to the session on its own. What counts as "the conversation" differs
between agents (do tool calls belong in it? system prompts? summaries?), so the handler decides.

### 9. A boring HTTP contract

The optional server exposes `POST /invocations` and `GET /ping` on port 8080. This is the same
container contract that Amazon Bedrock AgentCore Runtime uses, and it is plain enough to sit
behind any load balancer or serverless container platform. Streaming uses Server-Sent Events
because they work through proxies and need no client library.

`app.asgi()` returns a normal FastAPI application, so authentication, CORS, tracing middleware
and extra routes are added the usual way instead of through anycore-specific hooks.

### 10. Adapters implement the framework's interface, not the other way round

Each adapter subclasses the framework's own model base class (`BaseChatModel`, Strands `Model`,
CrewAI `BaseLLM`) and delegates to a `ModelProvider`. The framework remains in charge of its
agent loop, callbacks and tool execution, so its documentation and ecosystem still apply.

Frameworks that call models synchronously (CrewAI, LangChain's `invoke`) are bridged with
`run_sync`, which runs coroutines on one persistent background event loop. A persistent loop
matters because cloud SDK clients hold connection pools bound to the loop that created them.

## Extending anycore

### Add a provider

1. Create `src/anycore/providers/<name>.py` with a class that implements `chat` and `stream`
   (see `core/model.py` for the exact signatures). `providers/_common.py` has helpers for the
   repetitive parts: `require` (lazy import with a helpful error), `resolve_model`,
   `split_system`, `first_set`, `parse_arguments` and `translate_errors`.
2. Accept an optional pre-built `client=` in the constructor. It is how tests inject a fake,
   and how users bring custom transports or credentials.
3. Map the SDK's exceptions to the `ProviderError` hierarchy in one `_translate_error` function.
4. Register the class and its aliases in `providers/__init__.py` (`_PROVIDERS`, `_ALIASES`)
   and add an extra to `pyproject.toml`.
5. Add `tests/providers/test_<name>.py` with the SDK client mocked. Cover: text, tool calls,
   tool results, streaming, usage, stop reasons, option mapping and each error class.
6. Add the provider to the parametrized conformance test in
   `tests/integration/test_live_providers.py`.

A provider does not have to live in this repository. Any object with `chat` and `stream` works
with the runtime and every adapter.

### Add a framework adapter

1. Create `src/anycore/adapters/<framework>.py`. Import the framework at module top level; the
   module itself is only imported by users who have it installed.
2. Subclass the framework's model interface, convert its messages and tool definitions to
   anycore's (`adapters/_common.py` has `tool_from_openai_schema`), call the provider, and
   convert the result back. Preserve `ToolCall.extra` across the round trip.
3. Put a short usage example in the module docstring.
4. Test against the real framework with `FakeProvider`, guarded by `pytest.importorskip`.

### Add a session store

Implement `get`, `append` and `clear`. `Message.to_dict()` / `Message.from_dict()` give you a
JSON-safe representation. `examples/06_sqlite_session_store.py` is a complete reference.

## What is intentionally left out

- **An agent framework.** `ReActAgent` exists as a baseline and as living documentation of the
  provider contract, not as a competitor to LangGraph or Strands.
- **Built-in retries, rate limiting and caching.** These belong to the application or the SDK.
- **A plugin registry.** Protocols make one unnecessary.
- **Model catalogs and pricing tables.** They go stale faster than releases ship.

The guiding rule for new features: if it can be built *on top of* the two protocols without
changing them, it belongs in an example or a separate package rather than in the core.
