# Runs the offline quickstart agent as a container. No cloud credentials needed.
#
# Build from the repository root, then run:
#   docker build -f examples/Dockerfile -t anycore-quickstart .
#   docker run --rm -p 8080:8080 anycore-quickstart
#   curl -N localhost:8080/invocations -d '{"prompt": "Hello from a container"}'
#
# For your own agent, install anycore with the extras you use (for example
# "anycore[aws,server]") instead of copying the source, and copy your module
# in place of the quickstart.
FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install --no-cache-dir ".[server]"

COPY examples/00_quickstart.py agent.py

# The default bind address is 127.0.0.1; a container must listen on all interfaces.
EXPOSE 8080
USER nobody
CMD ["anycore", "serve", "agent:app", "--host", "0.0.0.0", "--port", "8080"]
