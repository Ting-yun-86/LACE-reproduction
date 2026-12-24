"""Evaluate the shipped Aircraft Landing portfolio on manifests marked test."""
import argparse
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
from lace.framework import run_solve, load_heuristic
from problems.aircraft_landing.spec import SPEC, _cfg

PROBLEM = ROOT / "problems" / "aircraft_landing"
HEURISTICS = sorted((PROBLEM / "portfolio").glob("heuristic_*.py"))


def evaluate(job):
    entry, budget, seed = job
    name, index = entry["file"], entry["case_idx"]
    path = f"{PROBLEM / 'instances' / name}::{index}"
    instance = SPEC.load_data(path)
    rows, best, winner, solution = [], None, None, None
    for j, file in enumerate(HEURISTICS):
        random.seed(seed + j)
        np.random.seed(seed + j)
        result = run_solve(SPEC, instance, load_heuristic(file), time_limit_s=budget)
        rows.append(dict(file=name, case_idx=index, heuristic=file.stem,
                         seed=seed+j, feasible=result.feasible, penalty=result.objective,
                         elapsed_s=round(result.elapsed_s, 6), budget_s=budget,
                         over_budget=result.elapsed_s > budget, error=result.error_msg))
        if result.feasible and (best is None or result.objective < best):
            best, winner, solution = result.objective, file.stem, result.solution
    score = 0.0
    if solution is not None:
        # Preserve original offsets even when the manifest starts at case_idx > 0.
        values = [None] * index + [best]
        score = _cfg.norm_score({name: (values, None)})[name][0][index]
        tools = SPEC.tools(SPEC.load_data(path))
        if not tools["is_feasible"](solution)[0] or not math.isclose(tools["objective"](solution), best):
            raise ValueError(f"Failed to recheck {path}")
    summary = dict(file=name, case_idx=index, planes=instance["num_planes"],
                   runways=instance["num_runways"], feasible_count=sum(r["feasible"] for r in rows),
                   best_penalty=best, first_best=winner, config_score=score,
                   in_config_dev=index in _cfg.get_dev().get(name, []))
    return summary, rows, solution


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--budget", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=Path, default=ROOT / "results" / "phase0" / "aircraft_test")
    args = p.parse_args()
    entries = json.loads((ROOT / "instances.json").read_text(encoding="utf-8"))["aircraft_landing"]
    test = [e for e in entries if e["split"] == "test"]
    if not test or len(HEURISTICS) != 10 or not args.budget > 0:
        raise ValueError("Expected a nonempty test split, 10 heuristics and a positive budget")
    jobs = [(e, args.budget, args.seed + 10*i) for i, e in enumerate(test)]
    args.out.mkdir(parents=True, exist_ok=False)
    print(f"{len(test)} test cases x 10 heuristics, {args.budget}s each, {args.workers} workers", flush=True)
    summaries, details, solutions = [], [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for summary, rows, solution in pool.map(evaluate, jobs):
            key = f"{summary['file']}::{summary['case_idx']}"
            print(f"{key}: best={summary['best_penalty']} feasible={summary['feasible_count']}/10", flush=True)
            summaries.append(summary)
            details.extend(rows)
            solutions[key] = solution
    for filename, records in [("summary.csv", summaries), ("runs.csv", details)]:
        with (args.out / filename).open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=records[0].keys())
            writer.writeheader()
            writer.writerows(records)
    (args.out / "solutions.json").write_text(json.dumps(solutions, indent=2), encoding="utf-8")
    print(f"Feasible cases: {sum(s is not None for s in solutions.values())}/{len(test)}")
    print(f"Mean config score: {sum(s['config_score'] for s in summaries)/len(test):.6f}")
    print(f"Over budget: {sum(r['over_budget'] for r in details)}/{len(details)}")


if __name__ == "__main__":
    main()
