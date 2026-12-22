# b-ray-worker

> **Early Access** — This project is in active development. APIs, configuration options, and behavior may change.

Dockerized Python worker service providing **face recognition** (InsightFace + ONNX Runtime) and **music identification** (`ShazamIO`, `AudD`, `ACRCloud`, or disabled) for **[jellyfin-plugin-b-ray](https://github.com/Uwedwa/jellyfin-plugin-b-ray)**.

## Quick Start (CPU)

```bash
cp .env.example .env
# Edit .env and set a strong XRAY_WORKER_TOKEN
docker compose up -d --build
```

The worker listens on host port `8790` (container port `8765`) by default.

### Mounting Persistent Volumes

Always mount **both** volumes so downloaded face models and cast embeddings survive container restarts:

- `./cache:/app/cache` — actor/character `.npy` embeddings
- `./insightface:/app/.insightface` — downloaded face model weights

### CUDA / GPU Image

Use `Dockerfile.cuda` on NVIDIA hosts (with the NVIDIA Container Toolkit installed):

```bash
docker build -f Dockerfile.cuda -t b-ray-worker:cuda .
docker run -d --name b-ray-worker-cuda --gpus all --restart unless-stopped \
  -p 8790:8765 \
  -v $(pwd)/cache:/app/cache \
  -v $(pwd)/insightface:/app/.insightface \
  -e XRAY_WORKER_TOKEN="change-me-to-a-strong-random-token" \
  -e FACE_MODEL=buffalo_l \
  -e MUSIC_PROVIDER=shazamio \
  b-ray-worker:cuda
```

## Face Model Selection & Licensing

**Pretrained InsightFace weights are NOT baked into the container images.** On first start, the worker downloads the model selected via `FACE_MODEL` from upstream into `/app/.insightface` (persist it via volume mount).

| `FACE_MODEL` | Notes |
| :--- | :--- |
| **`buffalo_l`** *(recommended default)* | Highest accuracy for live-action scenes. Upstream weights are licensed for **non-commercial research only**. |
| `buffalo_s` / `buffalo_sc` | Lighter/faster CPU options (same upstream license terms). |
| `antelopev2` | Alternative InsightFace pack (same upstream license terms). |

The `b-ray-worker` **source code** is licensed under **[MIT](LICENSE)**. Downloaded third-party model weights remain subject to their upstream licenses.

## Music Recognition (`MUSIC_PROVIDER`)

Choose the audio fingerprinting backend via `MUSIC_PROVIDER`:

| Provider | Cost / Key | Notes |
| :--- | :--- | :--- |
| **`shazamio`** *(default)* | Free, no API key | Unofficial client; great on TV/movie scenes with background dialogue. |
| **`audd`** | Requires `AUDD_API_TOKEN` | Official REST API ([AudD.io](https://audd.io/)). |
| **`acrcloud`** | Requires `ACRCLOUD_*` keys | Official API ([ACRCloud](https://www.acrcloud.com/)). |
| **`none`** | Disabled | Skips music recognition completely. |

A built-in **circuit breaker** pauses music lookups temporarily (`MUSIC_CIRCUIT_COOLDOWN_SECONDS`) after consecutive provider errors (`MUSIC_CIRCUIT_FAIL_THRESHOLD`) so face recognition is never delayed or rate-limit spammed.

## Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `XRAY_WORKER_TOKEN` | *(required)* | Shared Bearer token verified in constant time (`hmac.compare_digest`). Empty tokens are rejected (fail-closed). |
| `FACE_MODEL` | `buffalo_l` | Face model downloaded on first run (`buffalo_l`, `buffalo_s`, `buffalo_sc`, `antelopev2`). Also respects legacy `INSIGHTFACE_MODEL`. |
| `INSIGHTFACE_HOME` | `/app/.insightface` | Directory where downloaded face model weights are stored. |
| `FACE_THRESHOLD` | `0.32` | Cosine similarity threshold for live-action face matching. |
| `CCIP_THRESHOLD` | `0.21` | Distance threshold for optional anime CCIP matching. |
| `MAX_FACE_REFS` | `5` | Maximum reference embeddings stored per actor. |
| `MUSIC_PROVIDER` | `shazamio` | `shazamio`, `audd`, `acrcloud`, or `none`. |
| `AUDD_API_TOKEN` | *(empty)* | API token when `MUSIC_PROVIDER=audd`. |
| `ACRCLOUD_HOST` | *(empty)* | ACRCloud region host when `MUSIC_PROVIDER=acrcloud`. |
| `ACRCLOUD_ACCESS_KEY` | *(empty)* | ACRCloud access key. |
| `ACRCLOUD_ACCESS_SECRET` | *(empty)* | ACRCloud access secret. |
| `MUSIC_CIRCUIT_FAIL_THRESHOLD` | `3` | Consecutive music errors before opening the circuit breaker. |
| `MUSIC_CIRCUIT_COOLDOWN_SECONDS` | `120` | Cooldown duration while the music circuit breaker is open. |
| `ALLOWED_INTERNAL_IMAGE_HOSTS` | `10.0.3.3` | Comma-separated internal host/IP allowlist for fetching Jellyfin actor portraits (all other private/loopback/CGNAT/link-local targets are blocked against SSRF). |

## API Endpoints

- **`GET /health`** *(unauthenticated)* — Returns `{ "status": "ok", "model": "...", "music_provider": "...", "ready": true, "anime_ready": true }`.
- **`POST /analyze`** *(Bearer token required)* — Accepts `multipart/form-data` (`frame`, optional `audio`, `cast_json`, optional `tmdb_api_key`, `mode`, `speaker_hints_json`) and returns matched `actors`, `music`, and `music_error`.

## Security Notes

- Always set a strong random `XRAY_WORKER_TOKEN`.
- Keep the worker on a private LAN, Docker network, or VPN/tunnel (e.g. Tailscale/WireGuard), or place it behind HTTPS—never expose plain HTTP directly to the public internet.
- The container runs as non-root user `xray` (`UID 1000`) in `Dockerfile`.
