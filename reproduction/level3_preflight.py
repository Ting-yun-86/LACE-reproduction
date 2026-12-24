"""Offline infrastructure check only. No model, generation or evolution."""
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_lace import collect_instances
from problems.aircraft_landing.spec import SPEC
from lace.evolution.cpi import PENALTY, compute_cpi
from lace.evolution.evolve import evaluate_on_test, evaluate_portfolio
from lace.evolution.milp_selection import milp_select
from lace.evolution.rank_matrix import compute_rank_matrix


def main():
    paths = collect_instances("aircraft_landing", SPEC, max_total=7)[:5]
    if len(set(paths)) != 5:
        raise ValueError("Expected 5 distinct demo cases")
    train, test = paths[:3], paths[3:]
    portfolio = ROOT / "problems" / "aircraft_landing" / "portfolio"
    files = sorted(portfolio.glob("heuristic_*.py"))[:6]
    codes = [f.read_text(encoding="utf-8") for f in files]
    kwargs = dict(T_max=6, spec_module_path="problems.aircraft_landing.spec",
                  use_subprocess=True, n_workers=1, hard_kill_slack=2.0)
    print("OFFLINE ONLY: six shipped heuristics, no LLM or evolution", flush=True)
    print("Development:", [Path(x).name for x in train], flush=True)
    print("Test:", [Path(x).name for x in test], flush=True)
    matrix, info = evaluate_portfolio(SPEC, codes, train, **kwargs)
    print("Development penalty matrix:", matrix.tolist(), flush=True)
    chosen = milp_select(matrix, n_select=3, time_limit_s=20)
    ranks = compute_rank_matrix(matrix)
    def rank_sum(indices):
        return int(ranks[:, list(indices)].min(axis=1).sum())
    optimum = min(map(rank_sum, combinations(range(len(files)), 3)))
    if rank_sum(chosen) != optimum:
        raise ValueError("MILP solution disagrees with exhaustive ranking")
    names = [files[i].stem for i in chosen]
    print("MILP selected", names, "verified against 20 combinations", flush=True)
    evaluation = evaluate_on_test(SPEC, [codes[i] for i in chosen], test, **kwargs)
    feasible = sum(x < PENALTY for x in evaluation["per_instance_best"])
    result = dict(mode="offline_shipped_portfolio_only", generated=False,
                  time_budget_seconds=6, development_paths=train,
                  pool=[f.stem for f in files], development_penalties=matrix.tolist(),
                  development_details=info, selected=names, best_rank_sum=optimum,
                  development_cpi=compute_cpi(matrix[:, chosen]), test=evaluation,
                  feasible_test_cases=feasible)
    out = ROOT / "results" / "level3" / "offline_preflight.json"
    out.parent.mkdir(exist_ok=True, parents=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Offline test:", evaluation["per_instance_best"], f"{feasible}/2 feasible")
    if feasible != 2:
        raise RuntimeError("Inspect the saved worker diagnostics")


if __name__ == "__main__":
    main()
