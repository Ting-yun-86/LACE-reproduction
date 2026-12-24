"""Run the official Level 3 small demo and save its in-memory test metrics."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import run_lace
from reproduction.openai_client import DirectOpenAI

DEMO = ["--problem", "aircraft_landing", "--N", "3", "--I-iter", "1",
        "--T-max", "6", "--n-train", "3", "--n-test", "2"]


def read_key(variable):
    # The key is needed only in the calling process, never by evaluation workers.
    key = os.environ.pop(variable, "").strip()
    for other in ("OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        os.environ.pop(other, None)
    envfile = ROOT / ".env"
    if not key and envfile.is_file():
        for line in envfile.read_text(encoding="utf-8-sig").splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip().removeprefix("export ").strip() == variable:
                key = value.strip().strip('"').strip("'").strip()
    return key


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("openai", "openrouter"), default="openai")
    parser.add_argument("--check", action="store_true", help="local format check only")
    parser.add_argument("--effort", choices=("none", "low", "medium"), default="low")
    parser.add_argument("--max-calls", type=int, choices=range(1, 21), default=20)
    parser.add_argument("--problem", default="aircraft_landing",
                        help="problem slug; all other demo settings stay the same")
    args = parser.parse_args()
    command = ["--problem", args.problem, *DEMO[2:]]
    direct = args.provider == "openai"
    variable = "OPENAI_API_KEY" if direct else "OPENROUTER_API_KEY"
    key = read_key(variable)
    prefix_ok = (key.startswith("sk-") and not key.startswith("sk-or-")) if direct else key.startswith("sk-or-")
    configured = bool(prefix_ok and len(key) > 20 and key.isascii()
                      and not any(c.isspace() for c in key))
    model = "gpt-5.4-mini" if direct else os.getenv("LACE_MODEL") or run_lace.DEFAULT_MODEL
    print("Official Level 3 demo:", " ".join(command))
    print("Model:", model)
    print(variable, "present and format plausible:", configured, flush=True)
    if args.check:
        return
    if not configured:
        raise SystemExit(f"Set {variable} in the environment or the project .env first.")
    tag = "level3_" + args.provider + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "runs" / args.problem / tag
    out.mkdir(parents=True, exist_ok=False)
    print("Output:", out, flush=True)
    max_calls = args.max_calls if direct else 300
    (out / "demo_args.json").write_text(json.dumps(dict(args=command, model=model, run_tag=tag,
        provider=args.provider, max_calls=max_calls, reasoning_effort=args.effort if direct else None),
                                                  indent=2), encoding="utf-8")
    # Upstream computes the test matrix and CPI but prints only feasibility.
    evaluate = run_lace.evaluate_on_test
    evaluate_initial = run_lace.evaluate_portfolio

    def save_initial(*args, **kwargs):
        matrix, info = evaluate_initial(*args, **kwargs)
        payload = {"development_paths": args[2], "F_initial": matrix.tolist(), "infos": info}
        (out / "initial_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return matrix, info

    def save_test(*args, **kwargs):
        result = evaluate(*args, **kwargs)
        (out / "test_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        return result

    previous = sys.argv
    upstream_client = run_lace.OpenRouterClient
    clients = []

    def client_factory(**options):
        if not direct:
            options["api_key"] = key
            return upstream_client(**options)
        client = DirectOpenAI(key, options["model"], options["max_tokens"],
                              options["max_calls"], out / "usage.json", effort=args.effort)
        clients.append(client)
        return client

    try:
        run_lace.evaluate_portfolio = save_initial
        run_lace.evaluate_on_test = save_test
        run_lace.OpenRouterClient = client_factory
        # Upstream requires a nonempty CLI key. Only the factory receives the real key.
        sys.argv = ["scripts/run_lace.py", *command, "--run-tag", tag,
                    "--model", model, "--max-calls", str(max_calls), "--api-key", "in-memory"]
        run_lace.main()
    finally:
        sys.argv = previous
        run_lace.evaluate_portfolio = evaluate_initial
        run_lace.evaluate_on_test = evaluate
        run_lace.OpenRouterClient = upstream_client
        for client in clients:
            client.close()
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    results = json.loads((out / "test_results.json").read_text(encoding="utf-8"))
    for stage in ("initial", "final"):
        codes = json.loads((out / f"{stage}_portfolio.json").read_text(encoding="utf-8"))
        if len(codes) != 3:
            raise ValueError(f"Unexpected {stage} portfolio size: {len(codes)}")
    if not history or history[-1].get("iteration") != 1 or len(results["F_test"]) != 2:
        raise ValueError("Incomplete evolution or test output")
    print("Final development CPI:", history[-1]["cpi"])
    print("Test CPI:", results["cpi_test"], "Best penalties:", results["per_instance_best"])


if __name__ == "__main__":
    main()
