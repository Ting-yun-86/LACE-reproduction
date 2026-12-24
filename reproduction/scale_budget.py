"""Offline, fixed total nominal solver budget control for saved Aircraft Landing code.

With --run, only the additional local solver trials are executed. Without it,
rebuild the tables from saved observations. Never calls an LLM.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from reproduction import scale_aircraft as scale
from reproduction.scale_aircraft import digest, load, save, utc, PENALTY
from reproduction.scale_metrics import name, tied, csvout


def load_table(file):
    with file.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def indices(members):
    return [int(member[1:])-1 for member in members.split()]


def design(root):
    settings = load(root/"config.json")
    plan = load(root/"posthoc/plan.json")
    codes = load(root/"final_portfolio.json")
    cases = load(root/"split.json")["test"]
    paths = [c["path"] for c in cases]
    assert paths == plan["test_paths"] and [digest(c) for c in codes] == plan["final_hashes"]
    assert len(codes) == 10 and settings["budget"] == 10 and settings["seed"] == 42
    curve = {int(row["k"]): row for row in load_table(root/"analysis/size_curve.csv")}
    choices = dict(dev_1=curve[1]["selected_on_dev"], test_1=curve[1]["test_oracle"],
                   dev_2=curve[2]["selected_on_dev"], dev_4=curve[4]["selected_on_dev"],
                   test_4=curve[4]["test_oracle"], dev_5=curve[5]["selected_on_dev"],
                   full_10=curve[10]["selected_on_dev"])
    arms = {tag: indices(m) for tag, m in choices.items()}
    return codes, cases, paths, plan, arms


def observe(root, workers):
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY"):
        os.environ.pop(key, None)
    codes, cases, paths, plan, arms = design(root)
    target = root/"budget_control"
    design_data = dict(total_seconds=10, members=arms, seed=plan["seed"],
                       extra_seeds=plan["extra_seeds"], hashes=plan["final_hashes"], paths=paths,
                       pythonhashseed=42, workers=workers)
    if (target/"plan.json").exists():
        assert load(target/"plan.json") == design_data
    else:
        save(target/"plan.json", design_data)
    original = scale.WORKER
    try:
        for seed in [plan["seed"]]+plan["extra_seeds"]:
            scale.WORKER = original.replace("seed(42)", f"seed({seed})")
            for count in sorted({len(v) for v in arms.values()}-{1}):
                members = sorted({j for v in arms.values() if len(v)==count for j in v})
                for j in members:
                    file = target/str(seed)/f"k{count}_{name(j)}.json"
                    scale.parallel_batch(codes[j], paths, 10/count, workers, file)
                print(utc(), "seed", seed, "k", count, "programs", len(members), flush=True)
        save(target/"complete.json", dict(utc=utc(), finished=True))
    finally:
        scale.WORKER = original


def fetch(root, codes, paths, plan, seed, count, j):
    if count==1:
        if seed==plan["seed"]:
            primary=load(root/"test_results.json")
            return [(row[j], detail[j]) for row,detail in zip(primary["F_test"], primary["infos"])]
        file=root/"posthoc"/str(seed)/(plan["final_hashes"][j]+".json")
        budget=10
    else:
        file=root/"budget_control"/str(seed)/f"k{count}_{name(j)}.json"
        budget=10/count
    saved=load(file)
    assert saved["key"] == digest(json.dumps([codes[j], paths, budget]))
    assert len(saved["rows"])==len(paths) and all(saved["rows"])
    return saved["rows"]


def summarize(root, include_control=True):
    codes, cases, paths, plan, arms=design(root)
    output=root/"analysis"
    if include_control:
        assert load(root/"budget_control/complete.json")["finished"]
        control=load(root/"budget_control/plan.json")
        assert control["members"]==arms and control["hashes"]==plan["final_hashes"]
    fixed=[]
    controls=[]
    trials=[]
    gains=[]
    deltas=[]
    for seed in [plan["seed"]]+plan["extra_seeds"]:
        saved=load(root/"test_results.json")["F_test"] if seed==plan["seed"] else load(
            root/"posthoc"/f"final_seed_{seed}.json")["F"]
        F=np.asarray(saved)
        minimum=F.min(axis=1)
        dev_single=F[:,arms["dev_1"][0]]
        reference=F[:,arms["test_1"][0]]
        diff=reference-minimum
        good=dev_single<PENALTY
        top2=(np.sort(diff)[-2:].sum()/diff.sum()*100) if diff.sum()>0 else 0.
        for k,case in enumerate(cases):
            gains.append(dict(seed=seed,file=case["file"],case_idx=case["case_idx"],
                planes=case["planes"],runways=case["runways"],dev_single=dev_single[k],
                dev_single_valid=int(good[k]),test_single=reference[k],full=minimum[k],
                full_winners=" ".join(name(j) for j in np.flatnonzero(tied(F[k],minimum[k]))),
                gain_over_fixed_test_single=diff[k],
                fraction_pct=100*diff[k]/diff.sum() if diff.sum()>0 else 0.))
        deltas.append(dict(seed=seed,full_cpi=minimum.mean(),test_single_cpi=reference.mean(),
            test_single_gain_pct=100*diff.sum()/reference.sum(),top2_share_pct=top2,
            improved_cases=int((diff>1e-6).sum()),common_valid=int(good.sum()),
            dev_single_valid_only=dev_single[good].mean(),full_common=minimum[good].mean(),
            gain_on_common_pct=100*(1-minimum[good].mean()/dev_single[good].mean())))
        for tag, idx in arms.items():
            for equal in ([False, True] if include_control else [False]):
                count=len(idx) if equal else 1
                per_algo=10/count
                runs=[fetch(root,codes,paths,plan,seed,count,j) for j in idx]
                matrix=np.array([[r[0] for r in rows] for rows in runs]).T
                if count==1:
                    assert np.array_equal(F[:,idx],matrix)
                details=[r[1] for rows in runs for r in rows]
                status=Counter(r["status"] for r in details)
                elapsed=np.array([[r[1].get("elapsed",np.nan) for r in rows] for rows in runs]).T
                strict=matrix.copy()
                strict[(elapsed>per_algo)|~np.isfinite(elapsed)]=PENALTY
                best=matrix.min(axis=1)
                hard=strict.min(axis=1)
                avg=float(elapsed.sum(axis=1).mean()) if np.all(np.isfinite(elapsed)) else None
                group=dict(seed=seed,arm=tag,members=" ".join(name(j) for j in idx),k=len(idx),
                    seconds_per_member=per_algo,total_nominal=per_algo*len(idx),
                    cpi=best.mean(),covered=int((best<PENALTY).sum()),
                    strict_cpi=hard.mean(),strict_covered=int((hard<PENALTY).sum()),
                    mean_sum_elapsed_s=avg,missing_elapsed=int((~np.isfinite(elapsed)).sum()),
                    over_budget_ok=int(((matrix<PENALTY)&(elapsed>per_algo)).sum()),
                    n_ok=status["ok"],n_timeout=status["timeout"],n_hard_timeout=status["hard_timeout"],
                    n_infeasible=status["infeasible"],n_observations=int(matrix.size),
                    worse_vs_primary_full=int((best>minimum+1e-6).sum()),
                    better_vs_primary_full=int((best<minimum-1e-6).sum()))
                (controls if equal else fixed).append(group)
                if equal:
                    for i,c in enumerate(cases):
                        trials.append(dict(seed=seed,arm=tag,file=c["file"],case_idx=c["case_idx"],
                            planes=c["planes"],runways=c["runways"],best=best[i],strict=hard[i],
                            winners=" ".join(name(j) for v,j in zip(matrix[i],idx) if tied(v,best[i]) and v<PENALTY)))
    csvout(output/"fixed_subsets.csv",fixed)
    csvout(output/"gain_by_case.csv",gains)
    csvout(output/"fixed_baselines.csv",deltas)
    if include_control:
        csvout(output/"equal_budget.csv",controls)
        csvout(output/"equal_budget_cases.csv",trials)
    print("Checked",len(fixed),"fixed comparisons and",len(controls),"equal nominal budget comparisons.")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--workers",type=int,choices=range(1,9),default=7)
    actions=p.add_mutually_exclusive_group()
    actions.add_argument("--run",action="store_true",help="Execute only extra local solver trials")
    actions.add_argument("--fixed-only",action="store_true",help="Analyze original budget observations only")
    args=p.parse_args()
    if args.run:
        observe(args.folder,args.workers)
    summarize(args.folder,not args.fixed_only)
