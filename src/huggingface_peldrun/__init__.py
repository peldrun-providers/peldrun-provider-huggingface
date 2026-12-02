# src/huggingface_peldrun/__init__.py
"""
Hugging Face Inference Providers adapter for PELDRUN.

This package plugs Hugging Face's unified inference router into
PELDRUN's provider contract (``peldrun.llm.provider.v1``). It
supports:

  * **Chat completions** via the OpenAI-compatible surface at
    ``https://router.huggingface.co/v1/chat/completions`` — including
    tool calling, structured output, vision, and truthful SSE
    streaming.

  * **Text-to-image generation** via the native task endpoint at
    ``https://router.huggingface.co/{provider}/{model}`` — including
    FLUX, Stable Diffusion, SDXL, and other routed families.

  * **Model discovery** via ``https://router.huggingface.co/v1/models``,
    merged with hardcoded ``model_facts`` from ``manifest.json``.

The adapter class is re-exported here for convenience so downstream
code can do::

    from huggingface_peldrun import HuggingFaceAdapter

without reaching into the submodule directly. The PELDRUN
``ProviderFactory`` resolves the class via the manifest's
``entry_point`` (``huggingface_peldrun.adapter:HuggingFaceAdapter``),
which bypasses this re-export entirely — so removing it would not
break plugin loading.

Version invariant
-----------------
``__version__`` MUST stay in lock-step with the top-level ``version``
field in ``manifest.json``. The plugin loader reads the manifest for
display and compatibility checks; if the two diverge, users see a
stale version badge in the Store UI. We deliberately do not read the
manifest at import time here — the manifest may not be co-located
with the package during local development or unit testing, and a
failed read should never make the package unimportable.
"""

from __future__ import annotations

from huggingface_peldrun.adapter import HuggingFaceAdapter

__version__ = "1.0.0"

__all__ = ["HuggingFaceAdapter", "__version__"]
