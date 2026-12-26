FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    g++ \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Do NOT bake pretrained InsightFace weights (e.g. buffalo_l, non-commercial research only)
# into the redistributed container image. Users select FACE_MODEL (default: buffalo_l)
# and persist downloaded weights by mounting /app/.insightface.
ENV INSIGHTFACE_HOME=/app/.insightface
ENV FACE_MODEL=buffalo_l
RUN useradd -u 1000 -m -s /usr/sbin/nologin xray && \
    mkdir -p /app/.insightface /app/cache /app/models && \
    chown -R xray:xray /app

RUN pip uninstall -y opencv-python && \
    pip install --no-cache-dir --no-deps --force-reinstall "opencv-python-headless>=4.10.0,<5.0.0"
COPY --chown=xray:xray app.py .
COPY --chown=xray:xray worker/ ./worker/
USER xray
VOLUME ["/app/.insightface", "/app/cache", "/app/models"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python3 -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8765/health', timeout=4)"
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8765"]
