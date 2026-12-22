# Contributing to anycore

Thanks for your interest in improving anycore. The project is small on purpose, so most
contributions are a single file plus tests. This guide gets you from clone to green tests in a
couple of minutes.

## Ways to contribute

- **Report a bug** or a confusing error message. A failing snippet is the best bug report.
- **Add a provider** (a cloud or model API), **a framework adapter** or **a session store**.
- **Improve the docs or examples.** If something took you a while to figure out, that is a gap.
- **Pick up an issue** labeled `good first issue` or `help wanted`.

For anything larger than a bug fix, please open an issue first so we can agree on the shape
before you invest time.

## Development setup

You need Python 3.10 or newer.

```bash
git clone https://github.com/jeehakim/anycore
cd anycore
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
```

`dev` installs the three cloud SDKs, the HTTP server and the test tools. To work on a framework
adapter, add its extra, or install everything:

```bash
pip install -e ".[all,dev]"
```

No cloud account is needed: every unit test mocks the SDK client.

## The checks

CI runs exactly these four commands. Run them before you push:

```bash
ruff format .          # format
ruff check .           # lint
mypy                   # strict type check of src/anycore
pytest                 # tests
```

Tests for a framework you have not installed are skipped automatically, and so are the live
integration tests.

### Live integration tests

`tests/integration/` calls the real APIs with a handful of tiny requests. Each provider's tests
are skipped unless that provider is configured:

| Provider | Set these to run its tests |
|---|---|
| Bedrock | `BEDROCK_MODEL_ID` (plus AWS credentials and a region) |
| Azure OpenAI | `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT` (plus `AZURE_OPENAI_API_KEY` or `az login`) |
| Vertex AI / Gemini | `VERTEX_MODEL` and `GOOGLE_CLOUD_PROJECT` (or `GEMINI_API_KEY`) |

```bash
pytest -m integration
```

If your change touches a provider and you have access to that cloud, please run its integration
tests and say so in the pull request. If you do not have access, say that instead; a maintainer
will run them.

## Project layout

```
src/anycore/
  core/         types, protocols, runtime, HTTP server   (standard library only)
  providers/    one module per cloud                     (optional SDKs, lazily imported)
  adapters/     one module per agent framework           (optional frameworks)
  testing.py    FakeProvider for offline tests
  cli.py        `anycore serve` / `anycore invoke`
examples/       runnable, numbered examples (also exercised by tests/test_examples.py)
tests/          mirrors src/; integration/ holds the credential-gated tests
docs/           architecture and design decisions
```

[`docs/architecture.md`](docs/architecture.md) explains the design and has step-by-step guides
for adding a provider, an adapter or a session store.

## Guidelines

**Keep the core dependency-free.** `anycore.core` may import only the standard library
(`core/server.py` may import FastAPI). Third-party SDKs belong in `providers/` or `adapters/`,
behind an extra, and must not be imported when `anycore` is imported.

**Keep the public API small and stable.** Everything exported from `anycore/__init__.py` is
public. Changing a protocol (`ModelProvider`, `SessionStore`) breaks third-party implementations,
so those changes need an issue and a very good reason. Prefer `**extra` pass-through over new
normalized parameters.

**Type everything.** The package is checked with `mypy --strict`. Avoid `Any` in public
signatures unless the value really is arbitrary (payloads, provider-specific options).

**Test behavior, not implementation.** Provider tests mock the SDK client and assert on the
request sent and the normalized result. Adapter tests run the real framework against
`FakeProvider`. A bug fix should come with a test that fails without it.

**Write errors for the person who hits them.** Say what was wrong and what to do about it.

**Docstrings.** Public modules, classes and functions have Google-style docstrings. Comments
explain *why*, not *what*.

**No dead code, no TODOs.** Open an issue instead.

## Pull requests

1. Fork, then create a branch from `main`.
2. Make the change with tests, and update the docs, examples and `CHANGELOG.md`
   (under "Unreleased") when behavior changes.
3. Run the four checks above.
4. Open the pull request and fill in the template. Small, focused pull requests are reviewed
   fastest.

Commit messages: a short imperative subject ("Add Redis session store"), with a body explaining
the why when it is not obvious. No particular convention is enforced.

## Releases

Maintainers bump `__version__` in `src/anycore/__init__.py`, move the "Unreleased" notes in
`CHANGELOG.md` under the new version, and publish a GitHub release tagged `vX.Y.Z`. The
`release` workflow builds the package and uploads it to PyPI through trusted publishing.

anycore follows [Semantic Versioning](https://semver.org). Before 1.0, minor versions may
contain breaking changes; they are always called out in the changelog.

## Code of conduct

This project follows the [Contributor Covenant](CODE_OF_CONDUCT.md). Be kind and assume good
intent.

## License

By contributing, you agree that your contributions are licensed under the
[Apache License 2.0](LICENSE).
