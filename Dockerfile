FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY pyproject.toml README.md ./
COPY agent_sandbox ./agent_sandbox
COPY data ./data

RUN pip install --no-cache-dir . && useradd -m -u 1000 agent && chown -R agent:agent /app
USER agent

EXPOSE 8000
CMD ["uvicorn", "agent_sandbox.api:app", "--host", "0.0.0.0", "--port", "8000"]
