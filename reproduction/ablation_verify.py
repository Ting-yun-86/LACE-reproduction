"""Recover feasible, independently scored schedules for primary terminal comparisons.

The solver is re-run only with --run. The original scores are never replaced.
In ordinary analysis mode, reload schedules and recompute all costs offline.
"""
from __future__ import annotations
from pathlib import Path
from itertools import combinations
from math import isclose,isfinite,fsum
import sys
import argparse
import os
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_select import load,save,write_rows,DETERMINISTIC,idstr
from reproduction.scale_verify import CAPTURE
from reproduction import scale_aircraft as scale
from problems.aircraft_landing.spec import SPEC,_cfg


def inputs(root):
    data=root/"data"
    meta=load(data/"meta.json")
    choices=load(data/"choices.json")
    raw=load(data/"test_42.json")
    T=np.array(raw["F"])
    elapsed=np.asarray(raw["time"],dtype=float)
    cases=meta["split"]["test"]
    planned=[]
    terminal={r["rule"]:r["members"] for r in choices if r["mode"]=="rolling" and r["iteration"]==6}
    assert len(terminal)==5
    for i,c in enumerate(cases):
        active={k:{j for j in g if isclose(T[i,j],T[i,g].min(),rel_tol=1e-11,abs_tol=1e-6)} for k,g in terminal.items()}
        if c["file"] in ("airland8.txt","airland9.txt") and c["runways"]==1:
            active["probe_A54"]={53}
        while active:
            possible=set().union(*active.values())
            j=min(possible,key=lambda h:(-sum(h in v for v in active.values()),elapsed[i,h],h))
            uses=[k for k,g in active.items() if j in g]
            for k in uses:
                del active[k]
            planned.append(dict(row=i,file=c["file"],case_idx=c["case_idx"],member=idstr([j]),
                hash=meta["hashes"][j],expected=T[i,j],rules=uses,original_elapsed=elapsed[i,j]))
    return planned


def raw_path(job):
    return str(ROOT/"problems"/"aircraft_landing"/"instances"/job["file"])+"::"+str(job["case_idx"])


def verify_independently(data,schedule):
    n=data["num_planes"]
    assert set(schedule)==set(range(1,n+1))
    times=[schedule[k]["landing_time"] for k in range(1,n+1)]
    slots=[schedule[k]["runway"] for k in range(1,n+1)]
    costs=[]
    for i,plane in enumerate(data["planes"]):
        assert isfinite(times[i]) and plane["earliest"]<=times[i]<=plane["latest"]
        assert type(slots[i]) is int and 1<=slots[i]<=data["num_runways"]
        shift=times[i]-plane["target"]
        costs.append(abs(shift)*plane["penalty_early" if shift<0 else "penalty_late"])
    checked=0
    for i,j in combinations(range(n),2):
        if slots[i]!=slots[j]:
            continue
        checked+=1
        if times[i]<=times[j]:
            assert times[j]-times[i]>=data["separation"][i][j]
        if times[j]<=times[i]:
            assert times[i]-times[j]>=data["separation"][j][i]
    return fsum(costs),checked


def replay(root,planned):
    for variable in ("OPENAI_API_KEY","OPENROUTER_API_KEY"):
        os.environ.pop(variable,None)
    codes=load(root/"data/candidate_code.json")
    original=scale.WORKER
    try:
        scale.WORKER=original.replace("np.random.seed(42)","np.random.seed(42)\n"+CAPTURE)
        assert CAPTURE in scale.WORKER
        for i,job in enumerate(planned):
            target=root/"witness"/f"{i+1:02d}.json"
            if target.is_file():
                continue
            code=codes[job["member"]]
            assert scale.digest(code)==job["hash"]
            result,info=scale.run_one(code,raw_path(job),10.)
            solution=info.get("schedule")
            record=dict(job=job,result=result,status=info["status"],schedule=solution,
                        elapsed=info.get("elapsed"),matched=isclose(job["expected"],result,rel_tol=1e-11,abs_tol=1e-6))
            save(target,record)
            print(i+1,len(planned),job["member"],job["file"],job["case_idx"],job["expected"],result,flush=True)
    finally:
        scale.WORKER=original


def audit(root,planned):
    rows=[]
    for i,job in enumerate(planned):
        data=SPEC.load_data(raw_path(job))
        trial=load(root/"witness"/f"{i+1:02d}.json")
        assert trial["job"]==job
        score=direct=None
        pairs=0
        if trial["status"]=="ok":
            schedule={int(k):v for k,v in trial["schedule"].items()}
            score=_cfg.eval_func(**data,schedule=schedule)
            direct,pairs=verify_independently(data,schedule)
            assert isclose(direct,score,rel_tol=1e-11,abs_tol=1e-6) and isclose(score,trial["result"],abs_tol=1e-6)
        rows.append(dict(file=job["file"],case_idx=job["case_idx"],planes=data["num_planes"],
            runways=data["num_runways"],member=job["member"],rules=" ".join(job["rules"]),
            archived=job["expected"],replayed=trial["result"],original_evaluator=score,
            independent=direct,status=trial["status"],matched=int(trial["matched"]),
            original_elapsed=job["original_elapsed"],replay_elapsed=trial["elapsed"],pairs_checked=pairs))
    counts={rule:sum(r["matched"] for r in rows if rule in r["rules"].split()) for rule in DETERMINISTIC+("probe_A54",)}
    summary=dict(unique_schedules=len(rows),exact_matches=sum(v["matched"] for v in rows),
        recomputed=sum(v["independent"] is not None for v in rows),exact_matches_by_rule=counts,
        pairs_checked=sum(v["pairs_checked"] for v in rows),landings=sum(v["planes"] for v in rows if v["status"]=="ok"))
    write_rows(root/"tables/witness.csv",rows)
    save(root/"tables/witness.json",summary)
    print(summary,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--run",action="store_true")
    args=p.parse_args()
    jobs=inputs(args.root)
    if args.run:
        replay(args.root,jobs)
    audit(args.root,jobs)
