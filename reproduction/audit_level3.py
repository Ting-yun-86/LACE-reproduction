"""Validate saved Level 3 output and compare initial/selected portfolios without API calls."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lace.evolution.cpi import PENALTY, compute_cpi
from lace.evolution.evolve import evaluate_on_test
from lace.evolution.operators._common import extract_python
from problems.aircraft_landing.spec import SPEC


def analyze(folder, compare_initial):
    def load(file):
        return json.loads((folder / file).read_text(encoding="utf-8"))

    initial = load("initial_portfolio.json")
    final = load("final_portfolio.json")
    history = load("history.json")
    start = load("iters/iter_0000.json")
    train = load("initial_results.json")
    test = load("test_results.json")
    usage = load("usage.json")
    if len(initial) != 3 or len(final) != 3 or len(history) != 1:
        raise ValueError("Expected 3 heuristics, one iteration")
    step = history[0]
    if step != load("iters/iter_0001.json") or final != load("iters/current_portfolio.json"):
        raise ValueError("Iteration snapshot mismatch")
    if set(train["development_paths"]) & set(test["instance_paths"]):
        raise ValueError("Development/test overlap")
    original = np.array(train["F_initial"])
    selected = np.load(folder / "iters/current_train_F.npy", allow_pickle=False)
    held_out = np.array(test["F_test"])
    if original.shape != (3,3) or selected.shape != (3,3) or held_out.shape != (2,3):
        raise ValueError("Unexpected matrix shape")
    if not np.allclose([compute_cpi(x) for x in (original, selected, held_out)],
                       [start["cpi"], step["cpi"], test["cpi_test"]]):
        raise ValueError("CPI mismatch")
    if not np.allclose(held_out.min(axis=1), test["per_instance_best"]):
        raise ValueError("Test penalty mismatch")
    for j, idx in enumerate(step["selected_indices_in_pool"]):
        if idx < 3 and (initial[idx] != final[j] or not np.allclose(original[:, idx], selected[:, j])):
            raise ValueError("Retained heuristic mismatch")
    for name in ("prompt_tokens", "completion_tokens"):
        if sum(row[name] for row in usage["calls"]) != usage[name + "_total"]:
            raise ValueError("Token accounting mismatch")
    codes = {p.stem: extract_python(p.read_text(encoding="utf-8"))
             for p in (folder / "model_outputs").glob("call_*.txt")}
    audit = folder / "analysis"
    audit.mkdir(exist_ok=True)
    sources = {}
    for stage, portfolio in (("initial", initial), ("final", final)):
        for i, code in enumerate(portfolio, 1):
            file = f"{stage}_{i:02d}.py"
            compile(code, file, "exec")
            (audit / file).write_text(code, encoding="utf-8", newline="")
            sources[file] = {"calls": [k for k, src in codes.items() if code == src],
                             "sha256": hashlib.sha256(code.encode()).hexdigest()}
    print("Matched calls:", {f: s["calls"] for f, s in sources.items()}, flush=True)
    (audit / "sources.json").write_text(json.dumps(sources, indent=2), encoding="utf-8")
    matrices = [("dev", "initial", train["development_paths"], original),
                ("dev", "final", train["development_paths"], selected),
                ("test", "final", test["instance_paths"], held_out)]
    extra = audit / "initial_test_posthoc.json"
    if compare_initial and not extra.exists():
        print("Local post-hoc test of initial portfolio. No model requests.", flush=True)
        result = evaluate_on_test(SPEC, initial, test["instance_paths"], T_max=6,
                                  spec_module_path="problems.aircraft_landing.spec",
                                  use_subprocess=True, n_workers=1, hard_kill_slack=2.0)
        extra.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if extra.is_file():
        posthoc = load("analysis/initial_test_posthoc.json")
        matrix = np.asarray(posthoc["F_test"])
        if posthoc["instance_paths"] != test["instance_paths"] or matrix.shape != (2,3) or not math.isclose(compute_cpi(matrix),posthoc["cpi_test"]):
            raise ValueError("Unexpected post-hoc evaluation")
        matrices.insert(2, ("test", "initial_posthoc", posthoc["instance_paths"], matrix))
    with (audit / "scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["split","stage","case","H1","H2","H3","best_penalty","feasible"])
        for split, stage, paths, matrix in matrices:
            print(split, stage, matrix.tolist(), "CPI", compute_cpi(matrix), flush=True)
            for path, row in zip(paths, matrix):
                case = Path(path).name
                if "::" not in case:
                    case += "::0"
                writer.writerow([split, stage, case, *row, min(row), min(row) < PENALTY])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--compare-initial", action="store_true",
                        help="Run saved initial code on the two demo test cases, once.")
    args = parser.parse_args()
    analyze(args.folder, args.compare_initial)
