"""Offline tool-dependence check on the selected heuristic. No API or portfolio edits."""
import json
from pathlib import Path
import sys
import math
import random
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from problems.aircraft_landing.spec import SPEC, _cfg
from lace.framework import load_heuristic


def main(folder):
    audit = folder / "analysis"
    solve = load_heuristic(audit / "final_03.py")
    train = json.loads((folder / "initial_results.json").read_text(encoding="utf-8"))
    test = json.loads((folder / "test_results.json").read_text(encoding="utf-8"))
    paths = train["development_paths"] + test["instance_paths"]
    rows = []
    for path in paths:
        source = ROOT / "problems" / "aircraft_landing" / "instances" / Path(path).name
        for enabled in (True, False):
            random.seed(42)
            instance = SPEC.load_data(str(source))
            tools = dict(SPEC.tools(instance))
            called = []
            helper = tools.pop("ilp_aircraft_landing")

            def trace(*args, **kwargs):
                schedule = helper(*args, **kwargs)
                called.append(_cfg.eval_func(**instance, schedule=schedule) if schedule else None)
                return schedule

            if enabled:
                tools["ilp_aircraft_landing"] = trace
            start = time.perf_counter()
            result = solve(instance, tools, 6.0)
            elapsed = time.perf_counter() - start
            valid, reason = tools["is_feasible"](result)
            actual = _cfg.eval_func(**SPEC.load_data(str(source)), schedule=result["schedule"]) if valid else None
            if valid and not math.isclose(actual, tools["objective"](result)):
                raise ValueError("Mismatched objective")
            print(source.name, enabled, called, actual, round(elapsed, 3), flush=True)
            rows.append(dict(case=source.name, with_ilp=enabled, ilp_penalties=called,
                             feasible=valid, error=reason, penalty=actual, seconds=elapsed,
                             schedule=result["schedule"]))
    (audit / "tool_check.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
