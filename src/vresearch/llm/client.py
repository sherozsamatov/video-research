"""Unified multi-provider LLM client with Pydantic structured output, pacing, and retries."""

from __future__ import annotations

import asyncio
import json
import re
import time
from typing import TypeVar

from google import genai
from google.genai import types
from openai import AsyncOpenAI
from pydantic import BaseModel
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_exponential

from vresearch.config import Settings, parse_model_spec


T = TypeVar("T", bound=BaseModel)

_JSON_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _is_retryable_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    transient_markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "ratelimit",
        "too many requests",
        "timeout",
        "timed out",
        "503",
        "502",
        "500",
        "overloaded",
        "connection",
    )
    return any(marker in msg for marker in transient_markers)


def _extract_json_payload(raw_text: str) -> str:
    cleaned = _JSON_FENCE_RE.sub("", raw_text).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class _AsyncRateLimiter:
    """Simple minimum-interval pacer for RPM compliance."""

    def __init__(self, rpm: int) -> None:
        self.min_interval = 60.0 / max(1, rpm)
        self._lock = asyncio.Lock()
        self._last_call = 0.0

    async def wait(self) -> None:
        async with self._lock:
            now = time.monotonic()
            elapsed = now - self._last_call
            if elapsed < self.min_interval:
                await asyncio.sleep(self.min_interval - elapsed)
            self._last_call = time.monotonic()


class LLMClient:
    """Routes structured generation calls to Gemini or OpenAI-compatible backends."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._gemini_pacer = _AsyncRateLimiter(settings.gemini_rpm_limit)
        self._openai_pacer = _AsyncRateLimiter(18)
        self._gemini_client: genai.Client | None = None

    def _get_gemini_client(self) -> genai.Client:
        if self._gemini_client is None:
            if not self.settings.gemini_api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is missing. Set it in .env or switch PASS1_MODEL/SYNTHESIS_MODEL."
                )
            self._gemini_client = genai.Client(api_key=self.settings.gemini_api_key)
        return self._gemini_client

    def _get_openai_compat_client(self, provider: str) -> AsyncOpenAI:
        if provider == "openrouter":
            if not self.settings.openrouter_api_key:
                raise RuntimeError("OPENROUTER_API_KEY is missing.")
            return AsyncOpenAI(
                api_key=self.settings.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1",
            )
        if provider == "groq":
            if not self.settings.groq_api_key:
                raise RuntimeError("GROQ_API_KEY is missing.")
            return AsyncOpenAI(
                api_key=self.settings.groq_api_key,
                base_url="https://api.groq.com/openai/v1",
            )
        if provider == "deepseek":
            if not self.settings.deepseek_api_key:
                raise RuntimeError("DEEPSEEK_API_KEY is missing.")
            return AsyncOpenAI(
                api_key=self.settings.deepseek_api_key,
                base_url="https://api.deepseek.com",
            )
        if provider == "ollama":
            return AsyncOpenAI(
                api_key="ollama",
                base_url=self.settings.ollama_base_url,
            )
        raise ValueError(f"Unsupported LLM provider prefix: '{provider}'")

    async def _call_gemini(
        self,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
    ) -> T:
        client = self._get_gemini_client()
        await self._gemini_pacer.wait()
        resp = await client.aio.models.generate_content(
            model=model_id,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=schema_cls,
                temperature=0.1,
            ),
        )
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, schema_cls):
            return parsed
        if parsed is not None:
            return schema_cls.model_validate(parsed)
        raw_text = getattr(resp, "text", "") or ""
        return schema_cls.model_validate_json(_extract_json_payload(raw_text))

    async def _call_openai_compat(
        self,
        provider: str,
        model_id: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
    ) -> T:
        client = self._get_openai_compat_client(provider)
        await self._openai_pacer.wait()
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)
        enforced_system = (
            f"{system_prompt}\n\n"
            "Return ONLY valid JSON conforming strictly to this JSON Schema (no markdown fences):\n"
            f"{schema_json}"
        )
        kwargs: dict = {
            "model": model_id,
            "messages": [
                {"role": "system", "content": enforced_system},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0.1,
        }
        if provider in {"deepseek", "groq", "ollama"}:
            kwargs["response_format"] = {"type": "json_object"}

        resp = await client.chat.completions.create(**kwargs)
        content = resp.choices[0].message.content or ""
        return schema_cls.model_validate_json(_extract_json_payload(content))

    async def _call_with_retry(
        self,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
    ) -> T:
        provider, model_id = parse_model_spec(model_spec)
        async for attempt in AsyncRetrying(
            retry=retry_if_exception(_is_retryable_error),
            wait=wait_exponential(multiplier=2, min=4, max=60),
            stop=stop_after_attempt(4),
            reraise=True,
        ):
            with attempt:
                if provider == "gemini":
                    return await self._call_gemini(model_id, system_prompt, user_prompt, schema_cls)
                return await self._call_openai_compat(
                    provider, model_id, system_prompt, user_prompt, schema_cls
                )
        raise RuntimeError("Retry loop exited unexpectedly")

    async def generate_structured(
        self,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
    ) -> tuple[T, str]:
        """Generate validated structured output, falling back if configured."""
        try:
            result = await self._call_with_retry(model_spec, system_prompt, user_prompt, schema_cls)
            return result, model_spec
        except Exception as primary_err:
            fallback = self.settings.fallback_model.strip()
            if fallback and fallback != model_spec:
                try:
                    result = await self._call_with_retry(fallback, system_prompt, user_prompt, schema_cls)
                    return result, fallback
                except Exception as fallback_err:
                    raise RuntimeError(
                        f"Primary ({model_spec}) failed: {primary_err}; Fallback ({fallback}) failed: {fallback_err}"
                    ) from fallback_err
            raise
