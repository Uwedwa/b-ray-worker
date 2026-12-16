# b-ray-worker

> **Early Access / Erken Erişim:** This project is in active early-access development. APIs, configuration options, and behavior may change.

Dockerized Python worker service providing **face recognition** (InsightFace `buffalo_l` + ONNX Runtime) and **audio/music identification** (ShazamIO + FFmpeg) for the [jellyfin-plugin-b-ray](https://github.com/Uwedwa/jellyfin-plugin-b-ray) plugin.

## Quick Start

```bash
cp .env.example .env
# Edit .env and set a strong XRAY_WORKER_TOKEN
docker compose up -d --build
```

The worker listens on port `8790` (mapped to container port `8765`) by default.

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `XRAY_WORKER_TOKEN` | `changeme-xray-token` | Shared bearer/header token for plugin authentication |
| `INSIGHTFACE_MODEL` | `buffalo_l` | InsightFace model pack preloaded in the container |
| `FACE_THRESHOLD` | `0.32` | Cosine similarity threshold for face matching |
