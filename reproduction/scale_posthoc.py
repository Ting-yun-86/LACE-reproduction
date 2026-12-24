"""Score archived portfolios after search on the frozen manifest test split.

No API calls. Reuse a single observation per distinct program and case for the
whole trajectory; the original final test matrix takes priority at seed 42.
"""
import argparse
from pathlib import Path
import sys
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction import scale_aircraft as scale
from reproduction.scale_aircraft import digest, load, save, parallel_batch, utc


def portfolios(root):
    config = load(root / "config.json")
    return [load(root / "initial_portfolio.json")] + [
        load(root / f"iters/portfolio_iter_{i:04d}.json")
        for i in range(1, config["iterations"] + 1)
    ]


def score(root, repetitions=2, workers=7):
    if not (root / "complete.json").exists():
        raise ValueError("Run the post-hoc test only when evolution and final testing are complete")
    for variable in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        os.environ.pop(variable, None)
    groups = portfolios(root)
    target = root / "posthoc"
    development = np.load(root / "iters/current_train_F.npy", allow_pickle=False)
    idx = int(np.argmin(development.mean(axis=0)))
    selected = [digest(code) for code in groups[-1]]
    paths = [x["path"] for x in load(root / "split.json")["test"]]
    primary = load(root / "test_results.json")
    if paths != primary["instance_paths"] or groups[-1] != load(root / "final_portfolio.json"):
        raise ValueError("Different portfolio or test split")
    budget = load(root / "config.json")["budget"]
    seed = load(root / "config.json")["seed"]
    original = scale.WORKER
    unique = {digest(c): c for g in groups for c in g}
    print(utc(), "After search:", len(unique), "distinct programs in snapshots.", flush=True)
    save(target / "plan.json", dict(seed=seed, extra_seeds=list(range(seed+1,seed+1+repetitions)),
         development_pick=idx, test_paths=paths, final_hashes=selected,
         snapshot_hashes=[[digest(c) for c in g] for g in groups]))
    try:
        for current in range(seed, seed+repetitions+1):
            scale.WORKER = original.replace("seed(42)", f"seed({current})")
            cache = {}
            if current == seed:
                for j, h in enumerate(selected):
                    cache.setdefault(h, np.array(primary["F_test"])[:, j])
                codes = unique
            else:
                codes = {digest(c): c for c in groups[-1]}
            for h, code in codes.items():
                if h in cache:
                    continue
                vector, details = parallel_batch(code, paths, budget, workers,
                    target / str(current) / f"{h}.json")
                cache[h] = vector
                print(utc(), "seed", current, len(cache), "/", len(codes),
                      h[:10], "valid", sum(vector < scale.PENALTY), flush=True)
            if current == seed:
                for t, group in enumerate(groups):
                    f = np.column_stack([cache[digest(code)] for code in group])
                    if t == len(groups)-1:
                        f = np.asarray(primary["F_test"])
                    save(target / f"test_iter_{t:04d}.json",
                         dict(F=f.tolist(), cpi=scale.compute_cpi(f), t=t, seed=current))
            else:
                f = np.column_stack([cache[h] for h in selected])
                save(target / f"final_seed_{current}.json",
                     dict(F=f.tolist(), cpi=scale.compute_cpi(f), seed=current))
            print(utc(), "posthoc seed", current, "final CPI", scale.compute_cpi(f), flush=True)
        save(target / "complete.json", dict(utc=utc(), unique=len(unique), extra_seeds=repetitions))
    finally:
        scale.WORKER = original


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--extra-seeds", type=int, default=2)
    p.add_argument("--workers", type=int, default=7)
    a = p.parse_args()
    score(a.folder, a.extra_seeds, a.workers)
