"""Recheck the saved Aircraft Landing schedules with the CO-Bench evaluator."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from math import isclose
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from problems.aircraft_landing.spec import SPEC, _cfg


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def key(row):
    return f"{row['file']}::{row['case_idx']}"


def main(out):
    records = read_csv(out / "runs.csv")
    summary = read_csv(out / "summary.csv")
    saved = json.loads((out / "solutions.json").read_text(encoding="utf-8"))
    data = json.loads((ROOT / "instances.json").read_text(encoding="utf-8"))
    expected = {key(e) for e in data["aircraft_landing"] if e["split"] == "test"}
    grouped = defaultdict(list)
    for record in records:
        grouped[key(record)].append(record)
    if set(grouped) != expected or set(saved) != expected or {key(s) for s in summary} != expected or len(summary) != len(expected):
        raise ValueError("Case keys do not match the manifest test split")
    feasible = matches = 0
    for row in summary:
        case = key(row)
        runs = grouped[case]
        if len(runs) != 10 or {r["heuristic"] for r in runs} != {f"heuristic_{i:02d}" for i in range(1, 11)}:
            raise ValueError(f"{case}: missing or duplicate heuristic")
        penalties = [float(r["penalty"]) for r in runs if r["feasible"] == "True"]
        if len(penalties) != int(row["feasible_count"]):
            raise ValueError(f"{case}: inconsistent feasibility count")
        if not penalties:
            if saved[case] is not None or row["best_penalty"]:
                raise ValueError(f"{case}: unexpected solution")
            print(f"{case}: no feasible solution")
            continue
        example = SPEC.load_data(str(ROOT / "problems" / "aircraft_landing" / "instances" / case))
        schedule = {int(k): v for k, v in saved[case]["schedule"].items()}
        actual = _cfg.eval_func(**example, schedule=schedule)
        if not isclose(actual, min(penalties)) or not isclose(actual, float(row["best_penalty"])):
            raise ValueError(f"{case}: inconsistent penalty")
        feasible += 1
        matches += isclose(float(row["config_score"]), 1.0, abs_tol=1e-8)
    print(f"Verified {len(records)} unique runs, {feasible}/{len(expected)} feasible schedules.")
    print(f"Cases with config score 1: {matches}/{len(expected)}")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results" / "phase0" / "aircraft_test")
