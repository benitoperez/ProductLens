# ProductLens prototype: Streamlit app + specialized ML pipeline (CPU build).
# Local LLM runs in the separate "ollama" service (see docker-compose.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/cache/huggingface OLLAMA_HOST=http://ollama:11434

# hdbscan builds a C extension
RUN apt-get update && apt-get install -y --no-install-recommends build-essential curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
# CPU-only PyTorch keeps the image small; see README for the GPU variant
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

COPY . .

# Run as a non-root user
RUN useradd -m appuser && mkdir -p /cache && chown -R appuser /app /cache
USER appuser

EXPOSE 8501
HEALTHCHECK CMD curl -fs http://localhost:8501/_stcore/health || exit 1
# Inside the container Streamlit must listen on all interfaces; docker-compose
# publishes the port on 127.0.0.1 only, so the app is still reachable from this machine alone.
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501"]
