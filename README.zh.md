# dots-tts-open-tts

[English](./README.md) · **中文**

一个符合 [Open TTS](https://github.com/OpenTTSGroup/open-tts-spec) 规范、OpenAI 兼容的 HTTP 封装,底层为 [**dots.tts**](https://github.com/studio-dots-ai/dots.tts) —— 一个 2B 参数、全连续自回归、基于 48 kHz AudioVAE 的 TTS 系统。通过单个 FastAPI 服务暴露零样本声音克隆、原生分块流式合成以及多语言标签列表。

## 特性

- **OpenAI 兼容** 的 `POST /v1/audio/speech` —— 任意 OpenAI TTS SDK 可直接对接。
- **零样本声音克隆**:从 `/voices` 下的 `{id}.wav` + `{id}.txt` 参考文件对克隆,或通过一次性 `multipart` 上传。
- **原生流式**(`POST /v1/audio/realtime`,`Transfer-Encoding: chunked`)。
- **多语言**:24+ 语言标签外加 `auto_detect`,由 `GET /v1/audio/languages` 列出。
- **6 种输出格式**:`mp3` / `opus` / `aac` / `flac` / `wav` / `pcm`,统一 48 kHz 单声道。
- 单一 CUDA 镜像;首次运行自动从 HuggingFace Hub 下载权重。

`capabilities`:`clone=true`、`streaming=true`、`languages=true`、`design=false`、`builtin_voices=false`。dots.tts 是**纯克隆引擎** —— 所有 `voice` 必须使用 `file://` 前缀。

## 快速开始(Docker)

```bash
docker pull ghcr.io/openttsgroup/dots-tts-open-tts:latest

docker run --rm --gpus all -p 8000:8000 \
  -v ./voices:/voices:ro \
  -v ./cache:/root/.cache \
  -e DOTS_MODEL=dots-studio/dots.tts-soar \
  ghcr.io/openttsgroup/dots-tts-open-tts:latest
```

首次启动会把模型下载到 `/root/.cache`(建议挂载该目录以避免重复下载)。下载期间 `GET /healthz` 返回 `status="loading"`,模型就绪后转为 `"ok"`。

```bash
# 用 ./voices/alice.{wav,txt} 作为参考声音进行克隆
curl -X POST http://localhost:8000/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input": "你好,世界", "voice": "file://alice", "response_format": "wav"}' \
  --output out.wav
```

或使用 OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
client.audio.speech.create(
    model="dots.tts", voice="file://alice", input="你好,世界", response_format="mp3"
).stream_to_file("out.mp3")
```

## 模型

| `DOTS_MODEL` | 说明 | 建议 `num_steps` |
|---|---|---|
| `dots-studio/dots.tts-soar`(默认) | SOAR 对齐,克隆质量最佳 | `10`–`32`(默认 `10`) |
| `dots-studio/dots.tts-base` | 预训练基座 checkpoint | `10`–`32` |
| `dots-studio/dots.tts-mf` | MeanFlow 蒸馏 | `4` |
| `dots-studio/dots.tts-mf-2steps` | 固定两步 sCM | 由模型定义,不要覆盖 |
| `dots-studio/dots.tts-mf-1step` | 固定一步 MeanFlow | 由模型定义,不要覆盖 |

固定步数 checkpoint 会拒绝不兼容的 `num_steps`、`guidance_scale` 或 `ode_method` 覆盖。使用这些模型时,请不要设置对应的请求字段和环境变量。

## 配置

所有变量均可选,下表为默认值。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `DOTS_MODEL` | `dots-studio/dots.tts-soar` | HF 仓库 id 或本地路径 |
| `DOTS_DEVICE` | `auto` | `auto` / `cuda` / `cpu` |
| `DOTS_CUDA_INDEX` | `0` | 多卡时指定 GPU 序号 |
| `DOTS_DTYPE` | `bfloat16` | `float16` / `bfloat16` / `float32`(推理精度) |
| `DOTS_OPTIMIZE` | `false` | `torch.compile` 预热 —— 稳态更快,冷启动更慢 |
| `DOTS_MAX_GENERATE_LENGTH` | `500` | 最大音频 patch 总数(prompt + 生成) |
| `DOTS_NUM_STEPS` | 模型默认值 | 可选的 ODE/扩散采样步数覆盖 |
| `DOTS_GUIDANCE_SCALE` | 模型默认值 | 可选的 classifier-free guidance 系数覆盖 |
| `DOTS_SPEAKER_SCALE` | `1.5` | 默认参考说话人嵌入缩放 |
| `DOTS_ODE_METHOD` | 模型默认值 | 可选的 ODE 求解方法覆盖 |
| `VOICES_DIR` | `/voices` | 声音库挂载路径 |
| `DEFAULT_RESPONSE_FORMAT` | `mp3` | 默认输出格式 |
| `MAX_INPUT_CHARS` | `8000` | 输入文本长度上限(超限返回 `413`) |
| `MAX_AUDIO_BYTES` | `20971520` | `/v1/audio/clone` 上传大小上限 |
| `MAX_CONCURRENCY` | `1` | 同时进入引擎的推理数 |
| `MAX_QUEUE_SIZE` | `0` | 排队上限(`0` = 不限);超限返回 `503` |
| `QUEUE_TIMEOUT` | `0` | 排队等待超时秒数(`0` = 不限),超时返回 `503` |
| `CORS_ENABLED` | `false` | `true` 时对所有来源/方法/头开放跨域 |
| `HOST` / `PORT` / `LOG_LEVEL` | `0.0.0.0` / `8000` / `info` | uvicorn 绑定地址 + 日志级别 |

## API 参考

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/healthz` | 服务与模型状态、能力、并发快照 |
| GET | `/v1/audio/voices` | 列出 `file://` 克隆声音 |
| GET | `/v1/audio/voices/preview?id=<name>` | 返回某声音的参考 `wav` |
| GET | `/v1/audio/languages` | 支持的语言标签 |
| POST | `/v1/audio/speech` | 核心 TTS(OpenAI 兼容) |
| POST | `/v1/audio/clone` | `multipart` 一次性上传克隆 |
| POST | `/v1/audio/realtime` | 分块流式合成 |

下表"状态"含义:**required**(必填)·**supported**(被消费)·**ignored**(接受但永不使用)·**conditional**(条件生效)·**extension**(仅本实现特有)。

### POST /v1/audio/speech

| 字段 | 类型 | 默认 | 状态 | 说明 |
|---|---|---|---|---|
| `input` | string | — | required | 合成文本,`1..MAX_INPUT_CHARS` |
| `voice` | string | — | required | 必须为 `file://<id>`(纯克隆引擎) |
| `response_format` | enum | `mp3` | supported | `mp3`/`opus`/`aac`/`flac`/`wav`/`pcm` |
| `model` | string | null | ignored | OpenAI 兼容 |
| `speed` | float | `1.0` | ignored | dots.tts 无语速控制 |
| `instructions` | string | null | ignored | dots.tts 无 instruct 条件 |
| `language` | string | null | extension | 取自 `/v1/audio/languages` 的标签(如 `EN`、`ZH`、`口音:粤语`)或 `auto_detect`;为 null 时不附加语言标签 |
| `num_steps` | int | 模型默认值 | extension | ODE/扩散步数,`1..64`;优先级为请求 → 环境变量 → 模型 |
| `guidance_scale` | float | 模型默认值 | extension | CFG 系数,`0..10`;优先级为请求 → 环境变量 → 模型 |
| `speaker_scale` | float | `DOTS_SPEAKER_SCALE` | extension | 参考说话人嵌入缩放,`0..10` |
| `ode_method` | string | 模型默认值 | extension | ODE 求解方法;优先级为请求 → 环境变量 → 模型 |
| `normalize_text` | bool | `false` | extension | 先执行 WeTextProcessing 文本归一化 |
| `template_name` | enum | `tts` | extension | `tts`/`instruction_tts`/`text_to_audio`/`tts_interleave` |

### POST /v1/audio/clone

`multipart/form-data`。参考音频仅在内存中使用,**不**持久化到 `${VOICES_DIR}`。

| 字段 | 类型 | 默认 | 状态 | 说明 |
|---|---|---|---|---|
| `audio` | file | — | required | 参考音频(`.wav`/`.mp3`/`.flac`/`.ogg`/`.opus`/`.m4a`/`.aac`/`.webm`) |
| `prompt_text` | string | — | required | 参考音频的转录文本(非空) |
| `input` | string | — | required | 合成文本,`1..MAX_INPUT_CHARS` |
| `response_format` | string | `mp3` | supported | 见格式表 |
| `model` | string | null | ignored | OpenAI 兼容 |
| `speed` | float | `1.0` | ignored | dots.tts 无语速控制 |
| `instructions` | string | null | ignored | dots.tts 无 instruct 条件 |
| `language` | string | null | extension | 同 `/v1/audio/speech` |
| `num_steps` | int | 模型默认值 | extension | ODE/扩散步数,`1..64`;优先级为请求 → 环境变量 → 模型 |
| `guidance_scale` | float | 模型默认值 | extension | CFG 系数,`0..10`;优先级为请求 → 环境变量 → 模型 |
| `speaker_scale` | float | `DOTS_SPEAKER_SCALE` | extension | 参考说话人嵌入缩放,`0..10` |
| `ode_method` | string | 模型默认值 | extension | ODE 求解方法;优先级为请求 → 环境变量 → 模型 |
| `normalize_text` | bool | `false` | extension | WeTextProcessing 归一化 |
| `template_name` | string | `tts` | extension | 命名生成模板 |

### POST /v1/audio/realtime

请求体与 `/v1/audio/speech` 完全一致;响应为 `Transfer-Encoding: chunked`。可流式格式:`pcm`、`mp3`、`opus`、`aac`(`wav`/`flac` 返回 `422`)。字段表与上方 **POST /v1/audio/speech** 相同。

```bash
curl -N -X POST http://localhost:8000/v1/audio/realtime \
  -H 'Content-Type: application/json' \
  -d '{"input": "流式合成测试", "voice": "file://alice", "response_format": "mp3"}' \
  --output out.mp3
```

## 声音目录

将参考文件对放入挂载的 `${VOICES_DIR}`(默认 `/voices`):

```
voices/
├── alice.wav      # 必需 —— 参考音频(16 kHz+,5–15 秒,低噪声)
├── alice.txt      # 必需 —— alice.wav 的 UTF-8 转录(允许 BOM)
└── alice.yml      # 可选 —— 扁平 YAML 元信息(name/gender/language/tags 等)
```

文件对 `<id>.wav` + `<id>.txt` 通过 `voice: "file://<id>"` 引用。参考音频质量越高,克隆效果越好。建议以只读方式挂载(`-v ./voices:/voices:ro`)。

## 开发

```bash
git clone --recursive https://github.com/<owner>/dots-tts-open-tts.git
cd dots-tts-open-tts
docker build -f docker/Dockerfile -t dots-tts-open-tts:local .
```

上游引擎以 `engine` git submodule 形式固定。应用层位于 `app/`(`server.py`、`engine.py`、`config.py`、`schemas.py`、`audio.py`、`voices.py`、`concurrency.py`),以 `uvicorn app.server:app` 运行。

基于 [Open TTS 规范](https://github.com/OpenTTSGroup/open-tts-spec) 构建。
