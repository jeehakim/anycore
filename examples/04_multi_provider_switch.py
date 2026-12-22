"""The same agent on three clouds: switch providers with one line.

The agent below never mentions a cloud. Which model answers is decided by the
single ``get_provider(...)`` line, here driven by a command-line argument.

Prerequisites (install and configure only the clouds you want to try):
    pip install 'anycore[aws]'    + AWS credentials
    pip install 'anycore[azure]'  + AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_DEPLOYMENT
                                    (+ AZURE_OPENAI_API_KEY, or `az login` for keyless auth)
    pip install 'anycore[gcp]'    + GOOGLE_CLOUD_PROJECT and `gcloud auth application-default login`

Run:
    python examples/04_multi_provider_switch.py bedrock
    python examples/04_multi_provider_switch.py azure
    python examples/04_multi_provider_switch.py vertex
    python examples/04_multi_provider_switch.py all       # ask every configured cloud
"""

from __future__ import annotations

import asyncio
import sys

from anycore import AnyCore, AnyCoreError, Context, get_provider, tool
from anycore.adapters.react import ReActAgent

# "<provider>:<model>". Drop the model to read it from the provider's environment
# variable instead (BEDROCK_MODEL_ID, AZURE_OPENAI_DEPLOYMENT, VERTEX_MODEL).
PROVIDERS = {
    "bedrock": "bedrock:global.anthropic.claude-sonnet-5",
    "azure": "azure",  # the deployment name comes from AZURE_OPENAI_DEPLOYMENT
    "vertex": "vertex:gemini-3.5-flash",
}

QUESTION = "A train leaves at 09:40 and the trip takes 2 h 35 min. When does it arrive?"


@tool
def add_minutes(time: str, minutes: int) -> str:
    """Add minutes to a 24-hour clock time.

    Args:
        time: A time formatted as HH:MM.
        minutes: Minutes to add.
    """
    hours, mins = map(int, time.split(":"))
    total = (hours * 60 + mins + minutes) % (24 * 60)
    return f"{total // 60:02d}:{total % 60:02d}"


def build_app(provider_name: str) -> AnyCore:
    # ↓↓↓ The one line that picks the cloud. ↓↓↓
    model = get_provider(PROVIDERS[provider_name])
    # ↑↑↑ Everything below is identical on AWS, Azure and GCP. ↑↑↑

    app = AnyCore(model=model, name=f"portable-agent-{provider_name}")

    @app.entrypoint
    async def agent(payload: dict[str, str], context: Context) -> dict[str, object]:
        result = await ReActAgent(
            model=context.model,
            tools=[add_minutes],
            system="Answer in one short sentence. Use the tool for time arithmetic.",
            max_tokens=512,
        ).run(payload["prompt"])
        return {
            "answer": result.text,
            "model_calls": result.steps,
            "tokens": result.usage.total_tokens,
        }

    return app


async def ask(provider_name: str) -> None:
    print(f"\n=== {provider_name} ===")
    try:
        result = await build_app(provider_name).invoke({"prompt": QUESTION})
    except AnyCoreError as exc:  # not installed / not configured / provider error
        print(f"skipped: {exc}")
        return
    print(result["answer"])
    print(f"({result['model_calls']} model calls, {result['tokens']} tokens)")


async def main(choice: str = "bedrock") -> None:
    if choice != "all" and choice not in PROVIDERS:
        raise SystemExit(f"Unknown provider '{choice}'. Choose from: {', '.join(PROVIDERS)}, all")
    print(f"> {QUESTION}")
    for provider_name in PROVIDERS if choice == "all" else [choice]:
        await ask(provider_name)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1] if len(sys.argv) > 1 else "bedrock"))
