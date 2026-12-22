<h1 align="center">anycore</h1>

<p align="center">
  <b>One agent runtime core. Any cloud. Any framework.</b><br>
  Write your agent once and run it on AWS Bedrock, Azure OpenAI or Google Vertex AI,<br>
  with LangGraph, Strands, CrewAI or plain Python.
</p>

<p align="center">
  <a href="https://github.com/jeehakim/anycore/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/jeehakim/anycore/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://pypi.org/project/anycore/"><img alt="PyPI" src="https://img.shields.io/pypi/v/anycore?color=3775A9&logo=pypi&logoColor=white"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white">
  <a href="https://github.com/jeehakim/anycore/blob/main/LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-blue"></a>
  <img alt="Typed" src="https://img.shields.io/badge/typing-strict-informational">
  <a href="https://github.com/astral-sh/ruff"><img alt="Ruff" src="https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json"></a>
</p>

<p align="center">
  <img alt="A terminal session: the demo agent is served with `anycore serve` and a curl request streams a tool call and the answer back as Server-Sent Events" src="https://raw.githubusercontent.com/jeehakim/anycore/main/docs/demo.gif" width="740">
</p>

<p align="center"><sub>
  <a href="https://github.com/jeehakim/anycore/blob/main/docs/demo/agent.py">The demo agent</a>, served over HTTP.
  It uses the offline <code>FakeProvider</code>, a scripted stand-in for a model, so it runs with no cloud account;
  the runtime, the tool call and the streaming are real.
</sub></p>

---

```python
from anycore import AnyCore, get_provider, tool
from anycore.adapters.react import ReActAgent

model = get_provider("bedrock:global.anthropic.claude-sonnet-5")  # AWS
# model = get_provider("azure:my-gpt-deployment")                 # Azure
# model = get_provider("vertex:gemini-3.5-flash")                 # Google Cloud

app = AnyCore(model=model)


@tool
def get_weather(city: str) -> str:
    """Get today's weather for a city."""
    return f"Sunny and 24°C in {city}"


@app.entrypoint
async def agent(payload, context):
    history = await context.session.history()
    react = ReActAgent(context.model, tools=[get_weather])

    async for event in react.stream(payload["prompt"], history=history):
        if event.type == "text":
            yield event.text  # streamed to the caller
        elif event.type == "done":
            await context.session.add(*event.result.new_messages)  # remembered


app.run()  # POST /invocations (SSE streaming) + GET /ping on :8080
```

That is a complete, streaming, tool-calling agent with conversation memory and an HTTP
server. Changing clouds is the one `get_provider(...)` line; nothing else moves.

## Why this exists

Agent code tends to get welded to two things: **a cloud** (each one has its own SDK, message
format, streaming protocol, tool-call encoding and error types) and **a framework** (each one
has its own model class that you must implement or configure per provider).

Managed runtimes solve hosting, but they tie you to one vendor. Gateway libraries solve model
access, but they pull in a large dependency tree and stop at the API call.

anycore is the small piece in the middle:

- **One `ModelProvider` protocol** (two methods: `chat` and `stream`) with production-grade
  implementations for Bedrock, Azure OpenAI and Vertex AI / Gemini.
- **Thin adapters** that hand that provider to LangGraph, Strands or CrewAI, so every framework
  works on every cloud.
- **A tiny runtime**: an `@entrypoint`, sessions, streaming and an optional HTTP server that
  follows the same `/invocations` + `/ping` container contract as Amazon Bedrock AgentCore
  Runtime, so the same image runs on a laptop, Kubernetes, Cloud Run, Container Apps or ECS.

The core has **zero dependencies**. You install only the cloud SDKs and frameworks you use.

## Features

| | |
|---|---|
| **3 clouds, 1 interface** | Chat, streaming, tool calling, system prompts and inference settings behave the same on Bedrock (Converse API), Azure OpenAI and Vertex AI / Gemini. |
| **Framework adapters** | `AnyCoreChatModel` for LangGraph / LangChain, `AnyCoreModel` for Strands, `AnyCoreLLM` for CrewAI, plus a single-file `ReActAgent` when you want no framework at all. |
| **Streaming everywhere** | Async-generator entrypoints stream through `app.stream()` and as Server-Sent Events over HTTP. |
| **Sessions** | A three-method `SessionStore` protocol. In-memory by default; Redis, DynamoDB or Postgres is ~30 lines. |
| **Tools from functions** | `@tool` turns a typed Python function into a JSON-schema tool every provider understands. |
| **Helpful errors** | One exception hierarchy across clouds (`RateLimitError`, `AuthenticationError`, …) with `retryable`, `status_code` and actionable messages. |
| **Testable** | `FakeProvider` scripts model replies so agents can be unit-tested offline. |
| **Typed** | `mypy --strict` clean, ships `py.typed`. |

## Install

```bash
pip install "anycore[aws,server]"
```

Pick the extras you need:

| Extra | Installs | For |
|---|---|---|
| `aws` | `boto3` | `BedrockProvider` |
| `azure` | `openai`, `azure-identity` | `AzureOpenAIProvider` |
| `gcp` | `google-genai` | `VertexAIProvider` |
| `server` | `fastapi`, `uvicorn` | `app.run()` and `anycore serve` |
| `langgraph` / `strands` / `crewai` | the framework | the matching adapter |
| `providers` / `all` | all clouds / everything | |

Plain `pip install anycore` gives you the dependency-free core.

## Quickstart (60 seconds, no cloud account)

```bash
git clone https://github.com/jeehakim/anycore && cd anycore
pip install -e ".[server]"
python examples/00_quickstart.py
```

The quickstart uses `FakeProvider`, an offline stand-in for a model, so you can see the runtime,
streaming and sessions work before configuring any credentials. Serve the same agent over HTTP:

```bash
cd examples && anycore serve 00_quickstart:app
```

```bash
curl -N localhost:8080/invocations -H "X-Session-Id: demo" -d '{"prompt": "Hello over HTTP"}'
```

## Pick your cloud

Every provider takes the same call and returns the same types:

```python
reply = await provider.chat("Explain SSE in one sentence.", system="Be concise.", max_tokens=200)
print(reply.text, reply.usage.total_tokens, reply.stop_reason)

async for event in provider.stream("Count to five."):
    if event.type == "text":
        print(event.text, end="")
```

<details open>
<summary><b>AWS Bedrock</b></summary>

```bash
pip install "anycore[aws]"
aws configure          # or aws sso login, an instance role, etc.
```

```python
from anycore.providers import BedrockProvider

provider = BedrockProvider(model_id="global.anthropic.claude-sonnet-5", region="us-east-1")
```

Uses the Converse and ConverseStream APIs, so any Converse-capable model or inference profile
works. Credentials and region come from the standard boto3 chain. `model_id` falls back to
`BEDROCK_MODEL_ID`.
</details>

<details>
<summary><b>Azure OpenAI</b></summary>

```bash
pip install "anycore[azure]"
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com
export AZURE_OPENAI_DEPLOYMENT=<your deployment name>
export AZURE_OPENAI_API_KEY=...        # or omit it and use `az login` (keyless)
```

```python
from anycore.providers import AzureOpenAIProvider

provider = AzureOpenAIProvider()  # reads the variables above
provider = AzureOpenAIProvider(  # or be explicit
    model="my-gpt-deployment",
    azure_endpoint="https://my-resource.openai.azure.com",
)
```

With no API key the provider authenticates with Microsoft Entra ID through
`DefaultAzureCredential` (managed identity, workload identity, `az login`, …). Pass your own
`credential=` or `azure_ad_token_provider=` to control it.
</details>

<details>
<summary><b>Google Vertex AI / Gemini</b></summary>

```bash
pip install "anycore[gcp]"
gcloud auth application-default login
export GOOGLE_CLOUD_PROJECT=<your project>
export GOOGLE_CLOUD_LOCATION=global
```

```python
from anycore.providers import VertexAIProvider

provider = VertexAIProvider(model="gemini-3.5-flash")
provider = VertexAIProvider(model="gemini-3.5-flash", api_key="...")  # Gemini Developer API
```

Built on the `google-genai` SDK. Uses Application Default Credentials on Vertex AI; pass
`api_key=` to use the Gemini Developer API instead. `model` falls back to `VERTEX_MODEL`.
</details>

Model ids change often and differ per account, so anycore ships **no default model**: pass one,
or set the provider's environment variable. `get_provider("bedrock:<model>")`,
`get_provider("azure:<deployment>")` and `get_provider("vertex:<model>")` build the same objects
from a string, which is handy for configuration files and environment variables.

## Bring your framework

Adapters are thin: each one implements the framework's own model interface on top of a
`ModelProvider`. The framework keeps control of the agent loop; anycore supplies the model.

**LangGraph / LangChain**

```python
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from anycore.adapters.langgraph import AnyCoreChatModel

llm = AnyCoreChatModel(provider=provider).bind_tools(tools)


async def call_model(state: MessagesState):
    return {"messages": [await llm.ainvoke(state["messages"])]}


graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode(tools))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", tools_condition)
graph.add_edge("tools", "model")
agent = graph.compile()
```

**Strands Agents**

```python
from strands import Agent
from anycore.adapters.strands import AnyCoreModel

agent = Agent(model=AnyCoreModel(provider, temperature=0.2), tools=[...])
```

**CrewAI**

```python
from crewai import Agent
from anycore.adapters.crewai import AnyCoreLLM

researcher = Agent(role="Researcher", goal="...", backstory="...", llm=AnyCoreLLM(provider))
```

**No framework**

```python
from anycore.adapters.react import ReActAgent

result = await ReActAgent(provider, tools=[get_weather], system="Be brief.").run(
    "Weather in Seoul?"
)
print(result.text, result.steps, result.usage.total_tokens)
```

Inside an entrypoint, use `context.model` instead of a global `provider` and the agent stays
portable. Full, runnable versions of each are in [`examples/`](https://github.com/jeehakim/anycore/tree/main/examples).

## Serve over HTTP

```python
app.run()  # in code
```

```bash
anycore serve my_agent:app --host 0.0.0.0 --port 8080     # or from the CLI
anycore invoke my_agent:app '{"prompt": "hi"}' --stream   # call it without a server
```

| Endpoint | Behavior |
|---|---|
| `POST /invocations` | The JSON body is your entrypoint's `payload`. Regular handlers answer with JSON; streaming handlers answer with Server-Sent Events (`data: <json>` per chunk). |
| `GET /ping` | Health check: `{"status": "Healthy", "name": "<agent name>"}`. |

Send `X-Session-Id` to continue a conversation; the id is echoed back in the response headers.
Failures come back as JSON with a matching status code (429 for rate limits, 503 when the
provider is unavailable). Provider error details are written to the server log, not sent to
callers, because cloud error messages can name accounts and roles.
Need custom middleware, auth or extra routes? `app.asgi()` returns a regular FastAPI app.

A container image is three lines of real work; see [`examples/Dockerfile`](https://github.com/jeehakim/anycore/blob/main/examples/Dockerfile):

```bash
docker build -f examples/Dockerfile -t anycore-quickstart . && docker run -p 8080:8080 anycore-quickstart
```

## Sessions

```python
@app.entrypoint
async def agent(payload, context):
    history = await context.session.history()  # list[Message]
    reply = await context.model.chat([*history, {"role": "user", "content": payload["prompt"]}])
    await context.session.add({"role": "user", "content": payload["prompt"]}, reply.message)
    return reply.text
```

Sessions are in memory by default. For anything durable, implement three async methods and
pass the store to the runtime:

```python
class RedisSessionStore:  # satisfies anycore.SessionStore
    async def get(self, session_id: str) -> list[Message]: ...
    async def append(self, session_id: str, messages: Sequence[Message]) -> None: ...
    async def clear(self, session_id: str) -> None: ...


app = AnyCore(model=provider, session_store=RedisSessionStore())
```

[`examples/06_sqlite_session_store.py`](https://github.com/jeehakim/anycore/blob/main/examples/06_sqlite_session_store.py) is a complete,
working store in about 30 lines.

## Errors you can act on

```python
from anycore import AuthenticationError, ProviderError, RateLimitError

try:
    reply = await provider.chat("hi")
except RateLimitError:
    ...  # back off and retry
except AuthenticationError as exc:
    print(exc)  # says which credential is missing and how to fix it
except ProviderError as exc:
    print(exc.provider, exc.status_code, exc.retryable)
```

The same exceptions are raised on every cloud, and the original SDK exception is always
available as `exc.__cause__`.

## Test your agent offline

```python
from anycore.testing import FakeProvider


async def test_agent_uses_the_weather_tool():
    model = FakeProvider(
        [
            FakeProvider.tool_call("get_weather", {"city": "Seoul"}),
            "It is sunny in Seoul.",
        ]
    )
    result = await ReActAgent(model, tools=[get_weather]).run("Weather in Seoul?")

    assert result.text == "It is sunny in Seoul."
    assert len(model.calls) == 2
```

## Architecture

```mermaid
flowchart TB
    subgraph you["Your agent"]
        direction LR
        LG["LangGraph"] ~~~ ST["Strands"] ~~~ CR["CrewAI"] ~~~ PY["plain Python / ReActAgent"]
    end

    subgraph core["anycore"]
        direction TB
        RT["<b>AnyCore runtime</b><br/>@entrypoint · Context · sessions · streaming<br/>HTTP server (/invocations, /ping) · CLI"]
        MP["<b>ModelProvider protocol</b><br/>chat() · stream()<br/>Message · ToolCall · ChatResponse · StreamEvent"]
        RT --> MP
    end

    you -- "adapters" --> core
    MP --> BR["BedrockProvider<br/>AWS"]
    MP --> AZ["AzureOpenAIProvider<br/>Azure"]
    MP --> VX["VertexAIProvider<br/>Google Cloud"]
    MP -.-> OWN["your own provider"]
```

Three layers, each replaceable on its own: the **runtime** hosts your handler, the
**provider protocol** normalizes models, and **adapters** translate between that protocol and
each framework. [`docs/architecture.md`](https://github.com/jeehakim/anycore/blob/main/docs/architecture.md) explains the design decisions
and how to add a provider, an adapter or a session store.

## Examples

| Example | Shows |
|---|---|
| [`00_quickstart.py`](https://github.com/jeehakim/anycore/blob/main/examples/00_quickstart.py) | Runtime, streaming and sessions, fully offline |
| [`01_bedrock_custom.py`](https://github.com/jeehakim/anycore/blob/main/examples/01_bedrock_custom.py) | Custom tool-calling agent on AWS Bedrock |
| [`02_azure_langgraph.py`](https://github.com/jeehakim/anycore/blob/main/examples/02_azure_langgraph.py) | LangGraph graph on Azure OpenAI |
| [`03_vertex_strands.py`](https://github.com/jeehakim/anycore/blob/main/examples/03_vertex_strands.py) | Strands agent on Vertex AI / Gemini |
| [`04_multi_provider_switch.py`](https://github.com/jeehakim/anycore/blob/main/examples/04_multi_provider_switch.py) | The same agent on three clouds, switched with one line |
| [`05_crewai_adapter.py`](https://github.com/jeehakim/anycore/blob/main/examples/05_crewai_adapter.py) | Two-agent CrewAI crew on any cloud |
| [`06_sqlite_session_store.py`](https://github.com/jeehakim/anycore/blob/main/examples/06_sqlite_session_store.py) | A durable `SessionStore` in ~30 lines, offline |

## What anycore is not

- **Not an agent framework.** It has no planner, memory strategy or graph engine; bring
  LangGraph, Strands or CrewAI for that, or use the small `ReActAgent`.
- **Not a model gateway.** It covers three clouds deeply instead of a hundred APIs shallowly.
- **Not a managed service.** There is no hosted control plane; it is a library you run.

## Roadmap

- [ ] Multimodal content (images and documents) in the normalized `Message` type
- [ ] Normalized `tool_choice` and structured output across providers
- [ ] Retry and fallback helpers built on `ProviderError.retryable`
- [ ] OpenTelemetry tracing hooks
- [ ] More session stores (Redis, DynamoDB, Firestore, Postgres) as optional extras
- [ ] More providers (Anthropic API, OpenAI API, Ollama) and adapters (OpenAI Agents SDK, Pydantic AI)

Have an idea or a provider you need? [Open an issue](https://github.com/jeehakim/anycore/issues).

## Contributing

Contributions are welcome, and the codebase is small enough to read in an afternoon.
New providers, adapters and session stores are each a single file plus tests.
See [CONTRIBUTING.md](https://github.com/jeehakim/anycore/blob/main/CONTRIBUTING.md) to get set up in two commands.

```bash
pip install -e ".[dev]"
pytest
```

## License

[Apache 2.0](https://github.com/jeehakim/anycore/blob/main/LICENSE).

anycore is an independent open-source project. It is not affiliated with, endorsed by or
sponsored by Amazon Web Services, Microsoft or Google. Product names are trademarks of their
respective owners and are used only to describe compatibility.
