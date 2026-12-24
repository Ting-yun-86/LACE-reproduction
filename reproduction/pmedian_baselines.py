"""Score the initial and shipped portfolios on the small demo's instances (no model calls)."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lace.evolution.evolve import evaluate_on_test
from problems.p_median_capacitated.spec import SPEC


def main():
    run = Path(sys.argv[1]).resolve()
    base = ROOT / "problems/p_median_capacitated"
    first = str(base / "instances/pmedcap1.txt")
    paths = [first] + [f"{first}::{i}" for i in range(1, 5)]  # demo: 0-2 development, 3-4 test
    portfolios = {
        "initial": json.loads((run / "initial_portfolio.json").read_text(encoding="utf-8")),
        "final": json.loads((run / "final_portfolio.json").read_text(encoding="utf-8")),
        "shipped": [p.read_text(encoding="utf-8") for p in sorted((base / "portfolio").glob("heuristic_*.py"))],
    }
    out = {}
    for name, codes in portfolios.items():
        out[name] = evaluate_on_test(SPEC, codes, paths, T_max=6.0,
                                     spec_module_path="problems.p_median_capacitated.spec",
                                     use_subprocess=False, n_workers=6, hard_kill_slack=2.0)
        print(name, [round(v, 4) for v in out[name]["per_instance_best"]], flush=True)
    (run / "baselines.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
