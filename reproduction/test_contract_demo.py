"""Offline test of the contract launcher. Only HTTP responses are synthetic."""
import json
import sys

import httpx
import pytest

from reproduction import contract_demo as demo
from reproduction.openai_client import DirectOpenAI

FAKE = "sk-" + "test-only-" * 3


def test_loader_only_drops_evaluator():
    source = (demo.ROOT / "problems/aircraft_landing/config.py").read_text(encoding="utf-8")
    kept = demo.loader_only(source)
    assert "def load_data" in kept
    assert "eval_func" not in kept and "optimal_scores" not in kept and "def solve" not in kept


@pytest.mark.parametrize("problem", list(demo.CASES))
def test_official_pipeline_with_mock_transport(problem, tmp_path, monkeypatch):
    prompts = []

    def respond(request):
        assert request.url == "https://api.openai.com/v1/chat/completions"
        prompt = json.loads(request.content)["messages"][-1]["content"]
        prompts.append(prompt)
        if "INDEPENDENT reviewer" in prompt:
            text = "APPROVED"
        elif "OUTPUT contract (O)" in prompt:
            text = 'OUTPUT_SCHEMA = "x: int"\ndef make_solution(instance):\n    return {"x": 1}\n'
        elif "core of the TOOL library" in prompt:
            text = ("def is_feasible(instance, solution):\n    return True, None\n"
                    "def objective(instance, solution):\n    return 1.0\n")
        elif "HELPERS_PLAN" in prompt:
            text = "HELPERS_PLAN = []\n"
        else:
            text = 'DESCRIPTION = "d"\n# key: str\ndef load_data(path):\n    return {"key": "v"}\n'
        return httpx.Response(200, json={
            "id": "t", "object": "chat.completion", "model": demo.MODEL, "created": 1,
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": f"```python\n{text}```"
                                     if text != "APPROVED" else text}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}})

    real_import = demo.importlib.import_module
    real_root = demo.ROOT
    (tmp_path / "problems").mkdir()
    # Redirect output only; inputs still come from the repository.
    monkeypatch.setenv("OPENAI_API_KEY", FAKE)
    monkeypatch.setattr(demo, "DirectOpenAI", lambda *a, **k: DirectOpenAI(
        *a, **k, transport=httpx.MockTransport(respond)))

    class Root(type(real_root)):
        def __truediv__(self, name):
            return (tmp_path if name == "runs" else real_root) / name

    monkeypatch.setattr(demo, "ROOT", Root(real_root))
    monkeypatch.setattr(sys, "argv", ["demo", "--problem", problem])
    demo.main()
    out, = (tmp_path / problem).iterdir() if (tmp_path / problem).exists() else (tmp_path / "runs" / problem).iterdir()
    assert (out / "contract/spec.py").exists() and (out / "contract/config.py").exists()
    assert not any("def eval_func" in p for p in prompts if "TOOL library" in p)
    if problem == "aircraft_landing":
        assert not any("optimal_scores" in p or "Aircraft landing' (auto" in p for p in prompts)
    assert all(FAKE not in f.read_text(encoding="utf-8") for f in out.rglob("*") if f.is_file()
               and "__pycache__" not in f.parts)
    assert "OPENROUTER_API_KEY" not in demo.os.environ
