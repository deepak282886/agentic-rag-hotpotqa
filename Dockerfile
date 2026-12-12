# CPU demo image: the retriever runs on CPU; the LLM is expected to be an external vLLM endpoint.
# Build (not built in this run):  docker build -t agentic-rag-hotpotqa .
# Run:  docker run --rm -p 7861:7861 -e RAG_LLM_URL=http://host.docker.internal:8001/v1 agentic-rag-hotpotqa
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=7861 \
    RAG_CONFIG=agentic_verify \
    GRADIO_ANALYTICS_ENABLED=False

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-docker.txt .
RUN pip install --no-cache-dir -r requirements-docker.txt

COPY rag/ rag/
COPY app.py .
COPY data/ data/

EXPOSE 7861
CMD ["python", "app.py"]
