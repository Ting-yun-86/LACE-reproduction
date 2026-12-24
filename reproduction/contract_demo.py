"""Generate a problem contract with the official Stage One CLI and the OpenAI adapter.

The official generator, prompts, validators and repair limits are used unmodified.
Only the LLM client is replaced. The shipped evaluator is never shown to the model.
"""
import argparse
import ast
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import generate_contract as official
from reproduction.level3_demo import read_key
from reproduction.openai_client import DirectOpenAI

MODEL = "gpt-5.4-mini"
CASES = {
    # Runway counts exist only in the shipped parser, so load_data is adopted.
    # The worked example is another problem to avoid showing this problem's own spec.
    "aircraft_landing": dict(adopt=True, example="job_shop_scheduling", helpers=0),
    # The parser is generated too, and helpers come from the iterative designer.
    "p_median_capacitated": dict(adopt=False, example="aircraft_landing", helpers=2),
}


def loader_only(source):
    """Keep imports and load_data; drop the evaluator, reference scores and solver."""
    keep = [ast.get_source_segment(source, node) for node in ast.parse(source).body
            if isinstance(node, (ast.Import, ast.ImportFrom))
            or isinstance(node, ast.FunctionDef) and node.name == "load_data"]
    return "\n\n".join(keep) + "\n"


def full_statement(config):
    """DESCRIPTION plus the problem statement from the shipped solve() docstring.

    Only the text before the input and output sections is used, so neither the
    shipped solution format nor the evaluator is revealed.
    """
    doc = config.solve.__doc__
    return config.DESCRIPTION + "\n\n" + doc.split("Input kwargs:")[0].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--problem", choices=CASES, required=True)
    parser.add_argument("--effort", choices=("none", "low", "medium"), default="low")
    parser.add_argument("--max-calls", type=int, choices=range(1, 61), default=40)
    parser.add_argument("--full-statement", action="store_true",
                        help="append the clearer problem statement from the shipped docstring")
    args = parser.parse_args()
    key = read_key("OPENAI_API_KEY")
    if not key.startswith("sk-") or key.startswith("sk-or-") or len(key) <= 20:
        raise SystemExit("Set OPENAI_API_KEY in the environment or the project .env first.")
    case = CASES[args.problem]
    folder = ROOT / "problems" / args.problem
    tag = "contract_openai_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out = ROOT / "runs" / args.problem / tag
    out.mkdir(parents=True, exist_ok=False)
    config = importlib.import_module(f"problems.{args.problem}.config")
    (out / "description.txt").write_text(
        full_statement(config) if args.full_statement else config.DESCRIPTION, encoding="utf-8")
    command = ["--slug", args.problem, "--description", str(out / "description.txt"),
               "--instances", str(folder / "instances"), "--out", str(out / "contract"),
               "--model", MODEL, "--example", case["example"],
               "--target-helpers", str(case["helpers"])]
    if case["adopt"]:
        source = (folder / "config.py").read_text(encoding="utf-8")
        (out / "load_data.py").write_text(loader_only(source), encoding="utf-8")
        command += ["--load-data", str(out / "load_data.py")]
    (out / "demo_args.json").write_text(json.dumps(dict(
        problem=args.problem, model=MODEL, reasoning_effort=args.effort, max_calls=args.max_calls,
        full_statement=args.full_statement,
        **case), indent=2), encoding="utf-8")
    print("Output:", out, flush=True)
    clients = []

    def client_factory(**options):
        client = DirectOpenAI(key, options["model"], options["max_tokens"], args.max_calls,
                              out / "usage.json", effort=args.effort)
        clients.append(client)
        return client

    previous, upstream = sys.argv, official.OpenRouterClient
    try:
        official.OpenRouterClient = client_factory
        # The official CLI requires this variable. The real key stays in the factory.
        os.environ["OPENROUTER_API_KEY"] = "in-memory"
        sys.argv = ["scripts/generate_contract.py", *command]
        official.main()
    finally:
        os.environ.pop("OPENROUTER_API_KEY", None)
        sys.argv, official.OpenRouterClient = previous, upstream
        for client in clients:
            client.close()


if __name__ == "__main__":
    main()
