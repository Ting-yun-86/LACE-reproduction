"""Rerun only missing-math failures. Do not touch the original portfolio or scores."""
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lace.framework import load_heuristic, run_solve
from problems.aircraft_landing.spec import SPEC, _cfg

PROBLEM = ROOT / "problems" / "aircraft_landing"


def rerun(record):
    name, index = record["file"], record["case_idx"]
    path = str(PROBLEM / "instances" / name) + "::" + index
    instance = SPEC.load_data(path)
    fn = load_heuristic(PROBLEM / "portfolio" / "heuristic_08.py")
    # One local, in-memory change to the freshly imported function's module.
    fn.__globals__["math"] = math
    seed = int(record["seed"])
    random.seed(seed)
    np.random.seed(seed)
    result = run_solve(SPEC, instance, fn, time_limit_s=float(record["budget_s"]))
    if result.feasible:
        objective = _cfg.eval_func(**SPEC.load_data(path), schedule=result.solution["schedule"])
        if not math.isclose(objective, result.objective):
            raise ValueError(f"Objective mismatch on {path}")
    return dict(file=name, case_idx=index, seed=seed, budget_s=record["budget_s"],
                feasible=result.feasible, new_penalty=result.objective, elapsed_s=result.elapsed_s,
                error=result.error_msg), result.solution if result.feasible else None


def main(folder):
    with (folder / "runs.csv").open(encoding="utf-8-sig", newline="") as f:
        failed = [r for r in csv.DictReader(f) if r["heuristic"] == "heuristic_08"
                  and r["error"] == "solve() raised: NameError: name 'math' is not defined"]
    if not failed:
        print("No missing-math failures to diagnose.")
        return
    with (folder / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        best = {(r["file"], r["case_idx"]): float(r["best_penalty"]) for r in csv.DictReader(f)}
    output = folder.parent / (folder.name + "_diagnosis_08")
    output.mkdir(exist_ok=False)
    solutions, rows = {}, []
    with ProcessPoolExecutor(max_workers=5) as pool:
        for row, solution in pool.map(rerun, failed):
            key = (row["file"], row["case_idx"])
            row["original_portfolio_best"] = best[key]
            row["improved"] = row["feasible"] and row["new_penalty"] < best[key]
            solutions["::".join(key)] = solution
            rows.append(row)
            print(row, flush=True)
    with (output / "reruns.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    (output / "solutions.json").write_text(json.dumps(solutions, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "phase0" / "aircraft_test")
