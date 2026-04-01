# ─── Base image ───────────────────────────────────────────────────────────────
FROM python:3.10-slim

# Prevents Python from writing .pyc files and enables unbuffered stdout/stderr
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    # HuggingFace model to load (overridable at runtime)
    MODEL_NAME=jayesh1234343/qwen-python-instruct \
    MAX_NEW_TOKENS=300 \
    # Cache models inside the container layer (optional; bind-mount for persistence)
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# ─── System dependencies ──────────────────────────────────────────────────────
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ─── Python dependencies ──────────────────────────────────────────────────────
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ─── App source ───────────────────────────────────────────────────────────────
COPY app.py .
COPY index.html .
COPY dashboard.png .

# ─── Expose API port ──────────────────────────────────────────────────────────
EXPOSE 7860

# ─── Health check ─────────────────────────────────────────────────────────────
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

# ─── Run server ───────────────────────────────────────────────────────────────
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
