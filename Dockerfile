# Dockerfile - Misinformation Containment Environment
# HuggingFace Space deployment (SDK: docker), port 7860

FROM python:3.11-slim

LABEL maintainer="Aashritha Reddy"
LABEL description="Misinformation Containment Environment — OpenEnv RL Simulation"
LABEL version="1.0.0"

RUN apt-get update && apt-get install -y curl && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy all project files
COPY . .

# Non-root user (HF Space security requirement)
RUN useradd -m -u 1000 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 7860

ENV HOST=0.0.0.0
ENV PORT=7860
ENV MODEL_NAME=claude-3-haiku-20240307
ENV API_BASE_URL=https://api.anthropic.com

HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:7860/health || exit 1

CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]