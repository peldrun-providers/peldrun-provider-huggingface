# Hugging Face Inference Providers — PELDRUN Provider

> Chat completions and text-to-image generation across 15+ inference providers through Hugging Face's unified router.

This package plugs [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers) into PELDRUN's provider contract (`peldrun.llm.provider.v1`). One Hugging Face token, one router endpoint, one bill — and PELDRUN gets chat, tool calling, structured output, vision, reasoning, and image generation from the same adapter.

---

## What you get

| Capability | Supported | Endpoint |
|---|---|---|
| Chat completions (non-streaming) | ✅ | `POST https://router.huggingface.co/v1/chat/completions` |
| Chat completions (SSE streaming) | ✅ | same, with `"stream": true` |
| Tool calling (OpenAI function style) | ✅ | via `tools` / `tool_choice` |
| Structured output (`response_format`) | ✅ | via `response_format` |
| Vision (image input in messages) | ✅ | via `image_url` content parts |
| Reasoning text capture | ✅ | via `reasoning_content` / `reasoning` / `thinking` |
| Text-to-image generation | ✅ | `POST https://router.huggingface.co/{provider}/{model}` |
| Model discovery | ✅ | `GET https://router.huggingface.co/v1/models` |
| Parallel tool calls | ❌ | router does not guarantee it |
| Audio | ❌ | not in scope for this adapter |

---

## Install

```bash
pip install peldrun-provider-huggingface
```

Requires **Python 3.12** and **PELDRUN** ≥ the version that ships the `peldrun.llm.provider.v1` contract.

---

## Configure

You need a Hugging Face token with the **"Make calls to Inference Providers"** permission. Create one at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

| Field | Required | Description |
|---|---|---|
| **Hugging Face Token** (`api_key`) | ✅ | `hf_...` token sent as `Authorization: Bearer`. |
| **Router Endpoint** (`base_url`) | ✅ | Leave as `https://router.huggingface.co/v1`. A different value is ignored with a warning. |

The Store UI masks the token after saving. The adapter defensively rejects the masked placeholder (`••••••••`) if it ever leaks through — see `_MASKED_PLACEHOLDER` in `adapter.py`.

---

## Usage

### Chat — non-streaming

```python
from peldrun.llm import invoke_chat_llm

response = await invoke_chat_llm(
    provider="huggingface",
    model_id="Qwen/Qwen3-Coder-480B-A35B-Instruct",
    messages=[
        {"role": "user", "content": "Summarise RFC 7231 in three bullets."},
    ],
)
print(response.content)
```

### Chat — streaming

```python
from peldrun.llm import invoke_chat_llm_stream

async for event in invoke_chat_llm_stream(
    provider="huggingface",
    model_id="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Write a haiku about routers."}],
):
    if event.type == "content_delta":
        print(event.content_delta, end="", flush=True)
```

### Tool calling

```python
response = await invoke_chat_llm(
    provider="huggingface",
    model_id="zai-org/GLM-4.5",
    messages=[{"role": "user", "content": "What is the weather in Cairo?"}],
    tools=[
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Return current weather for a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ],
    tool_choice="auto",
)
for call in response.tool_calls:
    print(call.name, call.arguments)
```

### Image generation

Image models are routed to the native task endpoint automatically — no extra configuration. Prompt comes from the **last user message**; system prompts are intentionally not prepended.

```python
response = await invoke_chat_llm(
    provider="huggingface",
    model_id="black-forest-labs/FLUX.1-dev:fal-ai",
    messages=[
        {"role": "user", "content": "A red panda astronaut floating in orbit, studio lighting."},
    ],
    provider_options={
        "width": 1024,
        "height": 1024,
        "num_inference_steps": 28,
        "guidance_scale": 3.5,
        "seed": 42,
    },
)

for part in response.output_parts:
    if part.type == "image":
        print(part.mime_type, part.width, "x", part.height, part.size_bytes, "bytes")
        # part.data holds raw bytes; part.sha256 is a content hash.
```

Image models stream as a synthetic event sequence (`MESSAGE_START` → `IMAGE_OUTPUT` → `MESSAGE_COMPLETE`) so downstream consumers see the same contract as chat models. Errors surface as a `CONTENT_DELTA` + `MESSAGE_COMPLETE(finish_reason="error")` — never as a `PROVIDER_ERROR` — to avoid an automatic non-streaming retry that would double-bill the same failing call.

---

## Model discovery

The adapter merges two sources:

1. **Live** — `GET https://router.huggingface.co/v1/models`. Returns the OpenAI-compatible listing with per-provider metadata.
2. **Hardcoded** — `model_facts` in `manifest.json`. Fills in models the router does not list (notably text-to-image models), and provides stable token limits / capability flags for well-known models.

Live facts win for discovery freshness; hardcoded facts win for stability and for image models. Capability flags (`vision`, `trained_for_tool_use`, `reasoning`, `image_generation`) are surfaced to the model picker so the UI can badge them.

---

## How image detection works

Hugging Face text-to-image models live on a **different** endpoint (`/{provider}/{model}`) with a **different** payload (`{"inputs": ..., "parameters": {...}}`). Chat-completion models reject that payload with HTTP 400.

Detection uses two complementary signals:

1. **Marker list** in `adapter.py` (`_IMAGE_MODEL_MARKERS`). Fast, deterministic, works before discovery is warmed. Covers FLUX, Stable Diffusion, SDXL, Playground, DreamShaper, PhotoMaker, Lightning, Qwen-Image, Krea, Hyper-SD, Hunyuan, Kolors, PixArt. A new family is added with one line.
2. **Live discovery metadata** (`providers[].task == "text-to-image"`). Enriches the model picker so the UI badges image models even when their IDs are unfamiliar.

A **false negative is safe** (the request fails with the same 400 the user would have seen otherwise). A **false positive is worse** — a chat request routed to `/{provider}/{model}` returns bytes the runner cannot parse — so we require a known family marker rather than a loose regex.

---

## Errors

Every SDK exception is mapped to a canonical `ProviderError` subclass, so PELDRUN's retry / telemetry layer never has to inspect Hugging Face-specific exception types:

| Upstream | Canonical error |
|---|---|
| `401 AuthenticationError` | `ProviderAuthError` |
| `402 Payment Required` | `ProviderAuthError` (credits exhausted) |
| `403 PermissionDeniedError` | `ProviderAuthError` |
| `429 RateLimitError` | `ProviderRateLimitError` |
| `400 BadRequestError` | `ProviderInvalidRequestError` |
| `APITimeoutError` | `ProviderTimeoutError` |
| `APIConnectionError` | `ProviderConnectionError` |
| `5xx APIStatusError` | `ProviderUnavailableError` |

`asyncio.CancelledError` is re-raised untouched so cancellation propagates normally.

---

## Network permissions

The PELDRUN runtime enforcer builds its allowlist from `connection.base_url`. This adapter **injects** its computed endpoint into `connection.base_url` at construction time when the field is empty, so the enforcer permits the call without requiring the user to duplicate the URL. A user-supplied `base_url` that differs from `https://router.huggingface.co/v1` is ignored with a warning — the adapter always uses the canonical router.

All outbound HTTP goes to two hosts only:

- `router.huggingface.co` — chat, discovery, image generation
- External image CDN URLs returned by providers (only when the model returns a URL instead of inline bytes)

No other network egress is performed.

---

## Compatibility

- **PELDRUN contract:** `peldrun.llm.provider.v1`
- **Adapter style:** `v1` (`ADAPTER_STYLE = "v1"`)
- **Python:** `>=3.12,<3.13`
- **Dependencies:** `openai>=2.50.0,<3.0.0`, `httpx>=0.27,<0.28`

The adapter honors both constructor signatures used by `ProviderFactory`:

```python
# Modern style
HuggingFaceAdapter(context=...)

# Legacy style
HuggingFaceAdapter(connection=..., profile=...)
```

---

## Development

### Run unit tests

```bash
pytest tests/ -v
```

### Lint

```bash
ruff check src/
mypy src/
```

### Version invariant

`__version__` in `src/huggingface_peldrun/__init__.py` MUST stay in lock-step with the top-level `version` field in `manifest.json`. The plugin loader reads the manifest for display and compatibility checks; divergence shows a stale badge in the Store UI. A CI check enforces this.

---

## Documentation

- [Hugging Face Inference Providers](https://huggingface.co/docs/inference-providers)
- [Chat-completion task](https://huggingface.co/docs/inference-providers/tasks/chat-completion)
- [Text-to-image task](https://huggingface.co/docs/inference-providers/tasks/text-to-image)
- [Token creation](https://huggingface.co/settings/tokens)
- PELDRUN provider contract: `docs/providers/` in the main PELDRUN repo

---

## License

MIT. See `LICENSE` in the repository root.
