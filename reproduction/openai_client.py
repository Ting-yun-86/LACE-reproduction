"""Minimal LACE chat interface for the official OpenAI endpoint (SDK 1.0.x)."""
from pathlib import Path
import json
import threading

import httpx
from openai import APIError, OpenAI


class DirectOpenAI:
    """Supply the chat() and stats() interface used by the unmodified LACE operators."""

    def __init__(self, api_key, model, max_tokens, max_calls, output: Path, *,
                 effort="medium", transport=None):
        self.model = model
        self.max_calls = max_calls
        self.max_tokens = max_tokens
        self.output = output
        self.effort = effort
        self.lock = threading.Lock()
        self.calls = []
        self.client = OpenAI(
            api_key=api_key, base_url="https://api.openai.com/v1",
            timeout=120.0, max_retries=2,
            http_client=httpx.Client(transport=transport, follow_redirects=False, timeout=120.0),
        )

    def stats(self):
        with self.lock:
            return self._stats()

    def _stats(self):
        return {
            "model": self.model,
            "n_calls": sum(c["status"] == "ok" for c in self.calls),
            "n_failed_calls": sum(c["status"] == "error" for c in self.calls),
            "prompt_tokens_total": sum(c.get("prompt_tokens", 0) for c in self.calls),
            "completion_tokens_total": sum(c.get("completion_tokens", 0) for c in self.calls),
        }

    def _save(self):
        data = {**self._stats(), "calls": self.calls}
        self.output.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def chat(self, prompt, system=None):
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        with self.lock:
            if len(self.calls) >= self.max_calls:
                # Upstream catches Exception and requests another candidate indefinitely.
                raise SystemExit(f"Stopped at {self.max_calls} model calls.")
            entry = {"call": len(self.calls) + 1, "status": "pending",
                     "reasoning_effort": self.effort}
            self.calls.append(entry)
            self._save()
        print(f"OpenAI request {entry['call']}/{self.max_calls}", flush=True)
        try:
            # The paper's SDK pin predates typed reasoning parameters.
            response = self.client.chat.completions.create(
                model=self.model, messages=messages,
                extra_body={"max_completion_tokens": self.max_tokens,
                            "reasoning_effort": entry["reasoning_effort"], "store": False},
            )
        except APIError as exc:
            status = getattr(exc, "status_code", None)
            message = {
                400: "Check model and parameter compatibility.",
                401: "Check OPENAI_API_KEY.",
                403: "Check project permissions or region.",
                404: "Check model access.",
                429: "Check API credits and rate limits.",
            }.get(status, "Check connection and service availability.")
            with self.lock:
                entry.update(status="error", http_status=status)
                self._save()
            # Never log response bodies, which may contain credential fragments.
            raise SystemExit(f"OpenAI {type(exc).__name__} ({status}). {message}") from None
        choice = response.choices[0] if response.choices else None
        content = choice.message.content if choice else None
        def token_detail(group, field):
            detail = getattr(response.usage, group, None)
            return detail.get(field) if isinstance(detail, dict) else getattr(detail, field, None)

        with self.lock:
            entry.update(status="ok" if content and content.strip() else "error",
                         model=response.model, finish_reason=choice.finish_reason if choice else None,
                         reasoning_tokens=token_detail("completion_tokens_details", "reasoning_tokens"),
                         cached_tokens=token_detail("prompt_tokens_details", "cached_tokens"),
                         prompt_tokens=getattr(response.usage, "prompt_tokens", 0) or 0,
                         completion_tokens=getattr(response.usage, "completion_tokens", 0) or 0)
            self._save()
            if entry["finish_reason"] == "length" and entry["status"] == "error":
                if self.effort == "none":
                    raise SystemExit("Empty truncated completion with reasoning disabled.")
                self.effort = "none"
                print("No text before token limit. Disabling reasoning on subsequent calls.", flush=True)
        if entry["status"] != "ok":
            raise RuntimeError("OpenAI returned no candidate text")
        folder = self.output.parent / "model_outputs"
        folder.mkdir(exist_ok=True)
        (folder / f"call_{entry['call']:02d}.txt").write_text(content, encoding="utf-8")
        return content

    def close(self):
        self.client.close()
