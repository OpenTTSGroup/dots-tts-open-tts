# dots-tts-open-tts

**English** · [中文](./README.zh.md)

An [Open TTS](https://github.com/OpenTTSGroup/open-tts-spec)-compliant, OpenAI-compatible HTTP wrapper around [**dots.tts**](https://github.com/studio-dots-ai/dots.tts) — a 2B-parameter fully-continuous autoregressive TTS system with a 48 kHz AudioVAE. It exposes zero-shot voice cloning, native chunked streaming, and a published multilingual tag list through a single FastAPI service.

## Features

- **OpenAI-compatible** `POST /v1/audio/speech` — drop-in for any OpenAI TTS SDK.
- **Zero-shot voice cloning** from a `{id}.wav` + `{id}.txt` reference pair under `/voices`, or via one-shot `multipart` upload.
- **Native streaming** (`POST /v1/audio/realtime`, `Transfer-Encoding: chunked`).
- **Multilingual** — 24+ language tags plus `auto_detect`, listed at `GET /v1/audio/languages`.
- **6 output formats**: `mp3` / `opus` / `aac` / `flac` / `wav` / `pcm`, all at 48 kHz mono.
- Single CUDA image; auto-downloads weights from the HuggingFace Hub on first run.

`capabilities`: `clone=true`, `streaming=true`, `languages=true`, `design=false`, `builtin_voices=false`. dots.tts is **clone-only** — every `voice` must use the `file://` prefix.

## Quick Start (Docker)

```bash
docker pull ghcr.io/openttsgroup/dots-tts-open-tts:latest

docker run --rm --gpus all -p 8000:8000 \
  -v ./voices:/voices:ro \
  -v ./cache:/root/.cache \
  -e DOTS_MODEL=dots-studio/dots.tts-soar \
  ghcr.io/openttsgroup/dots-tts-open-tts:latest
```

The first start downloads the model into `/root/.cache` (mount it to avoid re-downloading). While downloading, `GET /healthz` returns `status="loading"`; it flips to `"ok"` once the model is ready.

```bash
# Clone a reference voice from ./voices/alice.{wav,txt}
curl -X POST http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input": "Hello world", "voice": "file://alice", "response_format": "wav"}' \
  --output out.wav
```

Or with the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
client.audio.speech.create(
    model="dots.tts", voice="file://alice", input="你好,世界", response_format="mp3"
).stream_to_file("out.mp3")
```

## Models

| `DOTS_MODEL` | Description | Suggested `num_steps` |
|---|---|---|
| `dots-studio/dots.tts-soar` (default) | SOAR-aligned; best cloning quality | `10`–`32` (default `10`) |
| `dots-studio/dots.tts-base` | Pretrained base checkpoint | `10`–`32` |
| `dots-studio/dots.tts-mf` | MeanFlow-distilled | `4` |
| `dots-studio/dots.tts-mf-2steps` | Fixed two-step sCM | Model-defined; do not override |
| `dots-studio/dots.tts-mf-1step` | Fixed one-step MeanFlow | Model-defined; do not override |

Fixed-step checkpoints reject incompatible `num_steps`, `guidance_scale`, or `ode_method` overrides. Leave the corresponding request fields and environment variables unset for those models.

## Configuration

All variables are optional; defaults shown.

| Variable | Default | Description |
|---|---|---|
| `DOTS_MODEL` | `dots-studio/dots.tts-soar` | HF repo id or local path |
| `DOTS_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `DOTS_CUDA_INDEX` | `0` | GPU index when multiple cards are present |
| `DOTS_DTYPE` | `bfloat16` | `float16` / `bfloat16` / `float32` (inference precision) |
| `DOTS_OPTIMIZE` | `false` | `torch.compile` warmup — faster steady state, slower cold start |
| `DOTS_MAX_GENERATE_LENGTH` | `500` | Max total audio patch count (prompt + generated) |
| `DOTS_NUM_STEPS` | model default | Optional ODE/diffusion sampling-step override |
| `DOTS_GUIDANCE_SCALE` | model default | Optional classifier-free guidance override |
| `DOTS_SPEAKER_SCALE` | `1.5` | Default reference speaker-embedding scale |
| `DOTS_ODE_METHOD` | model default | Optional ODE solver override |
| `VOICES_DIR` | `/voices` | Voice library mount path |
| `DEFAULT_RESPONSE_FORMAT` | `mp3` | Default output format |
| `MAX_INPUT_CHARS` | `8000` | Input text length cap (`413` over limit) |
| `MAX_AUDIO_BYTES` | `20971520` | Upload size cap for `/v1/audio/clone` |
| `MAX_CONCURRENCY` | `1` | Concurrent inferences allowed into the engine |
| `MAX_QUEUE_SIZE` | `0` | Queue cap (`0` = unbounded); over limit → `503` |
| `QUEUE_TIMEOUT` | `0` | Queue wait timeout in seconds (`0` = unbounded) → `503` |
| `CORS_ENABLED` | `false` | `true` opens CORS for all origins/methods/headers |
| `HOST` / `PORT` / `LOG_LEVEL` | `0.0.0.0` / `8000` / `info` | uvicorn bind + log level |

## API Reference

| Method | Path | Description |
|---|---|---|
| GET | `/healthz` | Service & model status, capabilities, concurrency snapshot |
| GET | `/v1/audio/voices` | List `file://` clone voices |
| GET | `/v1/audio/voices/preview?id=<name>` | Stream a voice's reference `wav` |
| GET | `/v1/audio/languages` | Supported language tags |
| POST | `/v1/audio/speech` | Core TTS (OpenAI-compatible) |
| POST | `/v1/audio/clone` | One-shot clone via `multipart` upload |
| POST | `/v1/audio/realtime` | Chunked streaming synthesis |

Status legend for the tables below: **required** · **supported** (consumed) · **ignored** (accepted, never used) · **conditional** · **extension** (this implementation only).

### POST /v1/audio/speech

| Field | Type | Default | Status | Description |
|---|---|---|---|---|
| `input` | string | — | required | Text to synthesize, `1..MAX_INPUT_CHARS` |
| `voice` | string | — | required | Must be `file://<id>` (clone-only engine) |
| `response_format` | enum | `mp3` | supported | `mp3`/`opus`/`aac`/`flac`/`wav`/`pcm` |
| `model` | string | null | ignored | OpenAI compatibility |
| `speed` | float | `1.0` | ignored | dots.tts has no speed control |
| `instructions` | string | null | ignored | dots.tts has no instruct conditioning |
| `language` | string | null | extension | Tag from `/v1/audio/languages` (e.g. `EN`, `ZH`, `口音:粤语`) or `auto_detect`; null leaves text untagged |
| `num_steps` | int | model default | extension | ODE/diffusion steps, `1..64`; request → env → model precedence |
| `guidance_scale` | float | model default | extension | CFG scale, `0..10`; request → env → model precedence |
| `speaker_scale` | float | `DOTS_SPEAKER_SCALE` | extension | Reference speaker-embedding scale, `0..10` |
| `ode_method` | string | model default | extension | ODE solver; request → env → model precedence |
| `normalize_text` | bool | `false` | extension | Run WeTextProcessing normalization first |
| `template_name` | enum | `tts` | extension | `tts`/`instruction_tts`/`text_to_audio`/`tts_interleave` |

### POST /v1/audio/clone

`multipart/form-data`. Reference audio is used in-memory and never persisted to `${VOICES_DIR}`.

| Field | Type | Default | Status | Description |
|---|---|---|---|---|
| `audio` | file | — | required | Reference clip (`.wav`/`.mp3`/`.flac`/`.ogg`/`.opus`/`.m4a`/`.aac`/`.webm`) |
| `prompt_text` | string | — | required | Transcript of the reference clip (non-empty) |
| `input` | string | — | required | Text to synthesize, `1..MAX_INPUT_CHARS` |
| `response_format` | string | `mp3` | supported | See §3.1 formats |
| `model` | string | null | ignored | OpenAI compatibility |
| `speed` | float | `1.0` | ignored | dots.tts has no speed control |
| `instructions` | string | null | ignored | dots.tts has no instruct conditioning |
| `language` | string | null | extension | Same as `/v1/audio/speech` |
| `num_steps` | int | model default | extension | ODE/diffusion steps, `1..64`; request → env → model precedence |
| `guidance_scale` | float | model default | extension | CFG scale, `0..10`; request → env → model precedence |
| `speaker_scale` | float | `DOTS_SPEAKER_SCALE` | extension | Reference speaker-embedding scale, `0..10` |
| `ode_method` | string | model default | extension | ODE solver; request → env → model precedence |
| `normalize_text` | bool | `false` | extension | WeTextProcessing normalization |
| `template_name` | string | `tts` | extension | Named generation template |

### POST /v1/audio/realtime

Same request body as `/v1/audio/speech`; responds with `Transfer-Encoding: chunked`. Streamable formats: `pcm`, `mp3`, `opus`, `aac` (`wav`/`flac` → `422`). The field table is identical to **POST /v1/audio/speech** above.

```bash
curl -N -X POST http://localhost:8000/v1/audio/realtime \
  -H 'Content-Type: application/json' \
  -d '{"input": "streaming hello", "voice": "file://alice", "response_format": "mp3"}' \
  --output out.mp3
```

## Voice Directory

Place reference pairs under the mounted `${VOICES_DIR}` (default `/voices`):

```
voices/
├── alice.wav      # required — reference audio (16 kHz+, 5–15 s, low noise)
├── alice.txt      # required — UTF-8 transcript of alice.wav (BOM allowed)
└── alice.yml      # optional — flat YAML metadata (name/gender/language/tags/…)
```

The pair `<id>.wav` + `<id>.txt` is addressed as `voice: "file://<id>"`. Higher-quality references produce better clones. Mount read-only (`-v ./voices:/voices:ro`).

## Development

```bash
git clone --recursive https://github.com/<owner>/dots-tts-open-tts.git
cd dots-tts-open-tts
docker build -f docker/Dockerfile -t dots-tts-open-tts:local .
```

The upstream engine is pinned as the `engine` git submodule. The app layer lives in `app/` (`server.py`, `engine.py`, `config.py`, `schemas.py`, `audio.py`, `voices.py`, `concurrency.py`) and runs as `uvicorn app.server:app`.

Built to the [Open TTS spec](https://github.com/OpenTTSGroup/open-tts-spec).
