"""Compare a generated contract with the shipped evaluator, without model calls.

Each probe is judged by both. The shipped eval_func is the ground truth.
Run with a folder produced by contract_demo.py. Writes contract_check.json there.
"""
from collections import Counter, defaultdict
import importlib
import importlib.util
import json
import math
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load_generated(folder):
    spec = importlib.util.spec_from_file_location("generated_contract", folder / "contract/spec.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.SPEC


def official(cfg, instance, solution):
    """Return (feasible, natural cost)."""
    try:
        return True, float(cfg.eval_func(**instance, **solution))
    except Exception:
        return False, None


def aircraft_probes(instance, seeds, rng):
    """Yield (kind, schedule) from known feasible schedules and controlled edits."""
    n, m = instance["num_planes"], instance["num_runways"]
    for schedule in seeds:
        def edit(**changes):
            i = rng.randrange(1, n + 1)
            out = {k: dict(v) for k, v in schedule.items()}
            for key, fn in changes.items():
                out[i][key] = fn(i, out)
            return out
        plane = instance["planes"]
        yield "feasible", schedule
        yield "too_early", edit(landing_time=lambda i, s: plane[i - 1]["earliest"] - 1)
        yield "too_late", edit(landing_time=lambda i, s: plane[i - 1]["latest"] + 1)
        yield "bad_runway", edit(runway=lambda i, s: m + 1)
        for _ in range(3):
            yield "random_time", edit(landing_time=lambda i, s: rng.uniform(
                plane[i - 1]["earliest"], plane[i - 1]["latest"]))
            if m > 1:
                yield "random_runway", edit(runway=lambda i, s: rng.randint(1, m))


def check_aircraft(cfg, spec, rng):
    from problems.aircraft_landing.spec import SPEC as shipped
    saved = json.loads((ROOT / "results/phase0/aircraft_test/solutions.json").read_text(encoding="utf-8"))
    for row in json.loads((ROOT / "instances.json").read_text(encoding="utf-8"))["aircraft_landing"]:
        path = ROOT / "problems/aircraft_landing/instances" / row["file"]
        address = f"{path}::{row['case_idx']}"
        instance = cfg.load_data(str(path))[row["case_idx"]]
        other = spec.load_data(address)
        assert other == instance, "adopted loader changed"
        seeds = []
        name = f"{row['file']}::{row['case_idx']}"
        if name in saved:
            seeds.append({int(k): v for k, v in saved[name]["schedule"].items()})
        built = shipped.tools(instance)["greedy_target_time_construct"]()
        built = (built or {}).get("schedule", built)
        if built and official(cfg, instance, {"schedule": built})[0]:
            seeds.append(built)
        group = "single_runway" if instance["num_runways"] == 1 else "multi_runway"
        for kind, s in aircraft_probes(instance, seeds, rng):
            order = range(1, instance["num_planes"] + 1)
            yield group, kind, other, official(cfg, instance, {"schedule": s}), s


def adapt_aircraft(instance, s):
    order = range(1, instance["num_planes"] + 1)
    return {"landing_times": [s[i]["landing_time"] for i in order], "runways": [s[i]["runway"] for i in order]}


def check_pmedian(cfg, spec, rng):
    path = ROOT / "problems/p_median_capacitated/instances/pmedcap1.txt"
    for idx, inst in enumerate(cfg.load_data(str(path))):
        other = spec.load_data(f"{path}::{idx}")
        assert (other["num_customers"], other["p"], other["capacity"], other["best_known"]) == (
            inst["n"], inst["p"], inst["Q"], inst["best_known"]), f"parsed header differs in case {idx}"
        assert [(c["customer_id"], c["x"], c["y"], c["demand"]) for c in other["customers"]] == \
            inst["customers"], f"parsed customers differ in case {idx}"
        customers, p, cap = inst["customers"], inst["p"], inst["Q"]
        ids = [c[0] for c in customers]

        def greedy(medians, own):
            room, assign = {m: cap for m in medians}, {}
            order = sorted(customers, key=lambda c: (not (own and c[0] in room), -c[3]))
            for cid, x, y, d in order:
                options = [cid] if own and cid in room else [m for m in medians if room[m] >= d]
                if not options:
                    return None
                where = {c[0]: c for c in customers}
                m = min(options, key=lambda q: math.dist((x, y), where[q][1:3]))
                room[m] -= d
                assign[cid] = m
            return {"medians": list(medians), "assignments": [assign[i] for i in ids]}

        bases = []
        while len(bases) < 20:
            s = greedy(rng.sample(ids, p), own=True)
            if s:
                bases.append(s)
        for s in bases:
            a, medians = s["assignments"], s["medians"]
            outside = next(i for i in ids if i not in medians)
            probes = {"feasible": s,
                      "all_to_one_median": dict(s, assignments=[medians[0]] * len(ids)),
                      "assigned_to_non_median": dict(s, assignments=[outside] + a[1:]),
                      "too_few_medians": dict(s, medians=medians[:-1]),
                      "unknown_median": dict(s, medians=medians[:-1] + [10 ** 6])}
            k = rng.randrange(len(ids))
            probes["random_reassignment"] = dict(s, assignments=a[:k] + [rng.choice(medians)] + a[k + 1:])
            swap = list(a)
            i, j = ids.index(medians[0]), ids.index(medians[1])
            swap[i], swap[j] = medians[1], medians[0]
            probes["median_serves_elsewhere"] = dict(s, assignments=swap)
            for kind, q in probes.items():
                ok, score = official(cfg, inst, dict(q, objective=0))
                yield "all", kind, other, (ok, inst["best_known"] / score if ok else None), q


def adapt_pmedian(instance, s):
    ids = [c["customer_id"] for c in instance["customers"]]
    where = {c["customer_id"]: c for c in instance["customers"]}
    cost = sum(math.floor(math.dist((where[i]["x"], where[i]["y"]), (where[m]["x"], where[m]["y"])))
               for i, m in zip(ids, s["assignments"]))
    return {"total_cost": cost, "medians": s["medians"], "assignments": dict(zip(ids, s["assignments"]))}


def main():
    folder = Path(sys.argv[1]).resolve()
    problem = json.loads((folder / "demo_args.json").read_text())["problem"]
    cfg = importlib.import_module(f"problems.{problem}.config")
    spec, rng = load_generated(folder), random.Random(42)
    run, adapt = ((check_aircraft, adapt_aircraft) if problem == "aircraft_landing"
                  else (check_pmedian, adapt_pmedian))
    table, objective = defaultdict(Counter), Counter()
    for group, kind, instance, (ok, cost), raw in run(cfg, spec, rng):
        tools, solution = spec.tools(instance), adapt(instance, raw)
        mine, _ = tools["is_feasible"](solution)
        verdict = "agree" if mine == ok else "wrongly_rejected" if ok else "wrongly_accepted"
        table[f"{group}/{kind}"][verdict] += 1
        if ok:
            # Objective is compared even when the generated checker rejects.
            value = spec._cfg_module.objective(instance, solution) if hasattr(spec, "_cfg_module") \
                else tools["objective"](solution)
            objective["equal" if math.isclose(value, cost, rel_tol=1e-9, abs_tol=1e-6) else "different"] += 1
    total = sum(table.values(), Counter())
    report = {"problem": problem, "probes": sum(total.values()), "verdicts": dict(total),
              "objective_on_feasible": dict(objective), "by_kind": {k: dict(v) for k, v in table.items()}}
    (folder / "contract_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
