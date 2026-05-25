from __future__ import annotations

import logging
import os
from types import SimpleNamespace
from functools import lru_cache

try:
    from dotenv import load_dotenv  # type: ignore
    load_dotenv()
except Exception:
    pass

MODEL = os.getenv("OPENAI_MODEL", "Qwen/Qwen2.5-7B-Instruct")

try:
    from openai import OpenAI  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    OpenAI = None

logger = logging.getLogger(__name__)


class _FallbackClient:
    class chat:
        class completions:
            @staticmethod
            def create(*args, **kwargs):
                stream = kwargs.get("stream", False)
                if stream:
                    return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="low confidence answer"))])])
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="low confidence answer"))]
                )


client = None
_LLM_STATUS = "unconfigured"
if OpenAI is not None:
    base_url = os.getenv("OPENAI_BASE_URL")
    api_key = os.getenv("OPENAI_API_KEY")
    if base_url and api_key:
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=10.0,
            max_retries=0,
        )
    else:
        client = _FallbackClient()
        _LLM_STATUS = "unconfigured"
else:
    client = _FallbackClient()
    _LLM_STATUS = "unconfigured"


def ask_qwen(messages):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception:
        return "low confidence answer"


def stream_qwen(messages):
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            temperature=0.2,
            stream=True
        )

        for chunk in response:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except Exception:
        yield "low confidence answer"


@lru_cache(maxsize=1)
def _probe_llm() -> tuple[bool, str]:
    if client is None or isinstance(client, _FallbackClient):
        return False, "unconfigured"

    try:
        client.models.list(timeout=2.0)
        return True, "available"
    except Exception as exc:
        logger.warning("LLM endpoint probe failed: %s", exc)
        return False, "unreachable"


def llm_available() -> bool:
    available, status = _probe_llm()
    global _LLM_STATUS
    _LLM_STATUS = status
    return available


def llm_status() -> str:
    global _LLM_STATUS
    if _LLM_STATUS == "unconfigured":
        available, status = _probe_llm()
        _LLM_STATUS = status
        if available:
            return "available"
    return _LLM_STATUS
