"""Offline-only tests for the local Level 3 interface, including the real LACE loop."""
import json
from pathlib import Path
import sys

import httpx
import pytest

from reproduction import level3_demo as demo
from reproduction.openai_client import DirectOpenAI

FAKE = "sk-" + "test-only-" * 3


def test_adapter_refuses_cross_provider_key(tmp_path, monkeypatch):
    monkeypatch.setattr(demo, "ROOT", tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-or-" + "test-only-" * 3)
    monkeypatch.setattr(sys, "argv", ["demo"])
    with pytest.raises(SystemExit, match="Set OPENAI_API_KEY"):
        demo.main()
    assert not (tmp_path / "runs").exists()


def test_auth_failure_is_terminal_and_redacted(tmp_path):
    def reject(request):
        return httpx.Response(401, json={"error": {"message": FAKE, "type": "invalid_request_error"}})
    output = tmp_path / "usage.json"
    adapter = DirectOpenAI(FAKE, "gpt-5.4-mini", 8192, 20, output, transport=httpx.MockTransport(reject))
    try:
        with pytest.raises(SystemExit, match="401") as error:
            adapter.chat("offline")
        assert FAKE not in str(error.value) + output.read_text()
        assert adapter.stats()["n_failed_calls"] == 1
    finally:
        adapter.close()


def test_empty_length_response_falls_back_once_then_stops(tmp_path):
    efforts = []

    def truncated(request):
        efforts.append(json.loads(request.content)["reasoning_effort"])
        return httpx.Response(200, json={
            "id": "offline", "object": "chat.completion", "model": "gpt-5.4-mini", "created": 1,
            "choices": [{"index": 0, "finish_reason": "length",
                         "message": {"role": "assistant", "content": ""}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 8192, "total_tokens": 8292,
                      "prompt_tokens_details": {"cached_tokens": 64},
                      "completion_tokens_details": {"reasoning_tokens": 8192}},
        })

    output = tmp_path / "usage.json"
    client = DirectOpenAI(FAKE, "gpt-5.4-mini", 8192, 16, output, effort="low",
                          transport=httpx.MockTransport(truncated))
    try:
        with pytest.raises(RuntimeError, match="no candidate"):
            client.chat("offline")
        with pytest.raises(SystemExit, match="reasoning disabled"):
            client.chat("offline")
        assert efforts == ["low", "none"]
        data = json.loads(output.read_text())
        assert data["n_failed_calls"] == 2 and data["completion_tokens_total"] == 16384
        assert data["calls"][0]["cached_tokens"] == 64
        assert data["calls"][0]["reasoning_tokens"] == 8192
    finally:
        client.close()


def test_full_demo_with_mock_transport(tmp_path, monkeypatch):
    # Only the HTTP response is synthetic. Evaluation uses the original ALP spec.
    requests = []
    def respond(request):
        requests.append(request)
        data = json.loads(request.content)
        assert request.url == "https://api.openai.com/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer " + FAKE
        assert data["model"] == "gpt-5.4-mini" and data["reasoning_effort"] == "low"
        assert data["max_completion_tokens"] == 8192 and data["store"] is False
        assert "temperature" not in data and "max_tokens" not in data
        assert FAKE not in str(data)
        code = (f"# offline fixture {len(requests)}\n"
                "def solve(instance, tools, time_limit_s):\n"
                "    return {'schedule': tools['greedy_target_time_construct']()}\n")
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "model": "gpt-5.4-mini", "created": 1,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": code}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30},
        })

    def offline(*args, **kwargs):
        return DirectOpenAI(*args, **kwargs, transport=httpx.MockTransport(respond))

    monkeypatch.setattr(demo, "ROOT", tmp_path)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=" + FAKE + "\n", encoding="utf-8")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_BASE_URL", "https://invalid.example")
    monkeypatch.setattr(demo, "DirectOpenAI", offline)
    monkeypatch.setattr(sys, "argv", ["demo"])
    real_main = demo.run_lace.main
    # Keep the real repo root for collect_instances, redirect only output via the tag.
    def local_main():
        pos = sys.argv.index("--run-tag") + 1
        sys.argv[pos] = str((tmp_path / "runs/aircraft_landing" / sys.argv[pos]).resolve())
        return real_main()
    monkeypatch.setattr(demo.run_lace, "main", local_main)
    previous = demo.run_lace.OpenRouterClient
    demo.main()
    assert demo.run_lace.OpenRouterClient is previous
    out, = (tmp_path / "runs/aircraft_landing").iterdir()
    assert len(requests) == 6
    assert all(FAKE not in f.read_text(encoding="utf-8") for f in out.rglob("*.json"))
    stats = json.loads((out / "usage.json").read_text())
    assert stats["n_calls"] == 6 and stats["prompt_tokens_total"] == 60
    assert stats["completion_tokens_total"] == 120
    result = json.loads((out / "test_results.json").read_text())
    assert all(len(row) == 3 and min(row) < 1e10 for row in result["F_test"])
    assert len(result["F_test"]) == 2
    assert (out / "iters/iter_0001.json").exists()
