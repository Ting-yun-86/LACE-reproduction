"""Re-score the supplied portfolio and independently check final test schedules.

--run launches additional solver processes without network or model calls.
No original observations are replaced. A witness is a later feasible schedule
that exactly reproduces the recorded cost, not the original returned schedule.
"""
from __future__ import annotations
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction import scale_aircraft as scale
from reproduction.scale_aircraft import load,save,digest,PENALTY,utc
from reproduction.scale_metrics import csvout,name,tied
from problems.aircraft_landing.spec import SPEC,_cfg

# Evaluate via the official worker. Capture the returned solution without
# modifying time accounting, feasibility checks, objective, or candidate text.
CAPTURE = """
import importlib
ev=importlib.import_module("lace.evolution.evolve")
run=ev.run_solve
score=ev.evaluate_one
kept={}
def capture(*args, **kwargs):
    result=run(*args, **kwargs)
    if result.feasible:
        kept["schedule"]=result.solution["schedule"]
    return result
def include(*args, **kwargs):
    value,info=score(*args, **kwargs)
    if info.get("status")=="ok":
        info.update(kept)
    return value,info
ev.run_solve=capture
ev.evaluate_one=include
"""


def source(root):
    codes=load(root/"final_portfolio.json")
    cfg=load(root/"config.json")
    cases=load(root/"split.json")["test"]
    results=load(root/"test_results.json")
    paths=[str(ROOT/"problems"/"aircraft_landing"/"instances"/c["file"])+"::"+str(c["case_idx"]) for c in cases]
    assert [c["path"] for c in cases]==results["instance_paths"]
    assert cfg["seed"]==42 and cfg["budget"]==10 and not cfg["mock"]
    assert [digest(s) for s in codes]==load(root/"posthoc/plan.json")["final_hashes"]
    assert len(paths)==15 and len(codes)==10
    return paths,cases,codes,results


def shipped():
    files=sorted((ROOT/"problems/aircraft_landing/portfolio").glob("heuristic_*.py"))
    assert [f.stem for f in files]==[f"heuristic_{i:02d}" for i in range(1,11)]
    return [f.read_text(encoding="utf-8") for f in files]


def diagnose_import(root, execute=False, workers=7):
    """Repeat only the supplied program's missing-math failures in memory."""
    directory=root/"verification"
    plan=load(directory/"plan.json")
    cases=load(root/"split.json")["test"]
    bad=load(directory/"shipped/08.json")["rows"]
    idx=[i for i,(_,d) in enumerate(bad) if "name 'math' is not defined" in d.get("msg","")]
    if not idx:
        return {}
    code="import math\n"+shipped()[7]
    paths=[plan["paths"][i] for i in idx]
    path=directory/"diagnose_08.json"
    if execute:
        for env in ("OPENAI_API_KEY","OPENROUTER_API_KEY"):
            os.environ.pop(env,None)
        scale.parallel_batch(code,paths,10,workers,path)
    if not path.exists():
        return {}
    trial=load(path)
    assert trial["key"]==digest(json.dumps([code,paths,10]))
    scores=np.array([[row[0] for row in load(directory/"shipped"/f"{i+1:02d}.json")["rows"]]
                     for i in range(10)]).T
    base=scores.min(axis=1)
    rows=[]
    assert len(trial["rows"])==len(idx)
    for i,(value,info) in zip(idx,trial["rows"]):
        scores[i,7]=value
        rows.append(dict(file=cases[i]["file"],case_idx=cases[i]["case_idx"],status=info["status"],
                         original_best=base[i],diagnostic_cost=value,diagnostic_best=scores[i].min()))
    csvout(root/"analysis/shipped_08_diagnosis.csv",rows)
    new=scores.min(axis=1)
    return dict(import_diagnostic_cases=len(rows),import_diagnostic_valid=sum(r["status"]=="ok" for r in rows),
                import_diagnostic_improved=int((new<base-1e-6).sum()),import_diagnostic_cpi=new.mean())


def run(root,workers):
    for env in ("OPENAI_API_KEY","OPENROUTER_API_KEY"):
        os.environ.pop(env,None)
    paths,cases,codes,results=source(root)
    saved=np.array(results["F_test"])
    expected=saved.min(axis=1)
    directory=root/"verification"
    worker=scale.WORKER
    try:
        scale.WORKER=worker.replace("np.random.seed(42)","np.random.seed(42)\n"+CAPTURE)
        for i,case in enumerate(cases):
            target=directory/"witness"/f"{i+1:02d}.json"
            if target.exists():
                continue
            winners=np.flatnonzero(tied(saved[i],expected[i]))
            order=sorted(winners,key=lambda j:results["infos"][i][j].get("elapsed",1e9))
            trials=[]
            for j in order:
                score,info=scale.run_one(codes[j],paths[i],10)
                trials.append(dict(member=name(j),cost=score,status=info["status"],elapsed=info.get("elapsed")))
                if info["status"]=="ok" and math.isclose(score,expected[i],abs_tol=1e-6,rel_tol=1e-10):
                    save(target,dict(file=case["file"],case_idx=case["case_idx"],member=name(j),
                        hash=digest(codes[j]),cost=score,seed=42,trials=trials,schedule=info["schedule"]))
                    break
            else:
                save(directory/"unmatched"/target.name,dict(case=case,expected=expected[i],trials=trials))
                raise RuntimeError(f"No matching schedule in replay for {paths[i]}")
            print(utc(),"verified witness",i+1,name(j),score,flush=True)
    finally:
        scale.WORKER=worker
    official=shipped()
    run_plan=dict(files=[digest(code) for code in official],paths=paths,budget=10,workers=workers,seed=42)
    if (directory/"plan.json").exists():
        assert run_plan==load(directory/"plan.json")
    else:
        save(directory/"plan.json",run_plan)
    for j,code in enumerate(official):
        scores,_=scale.parallel_batch(code,paths,10,workers,directory/"shipped"/f"{j+1:02d}.json")
        print(utc(),"shipped",j+1,"valid",int((scores<PENALTY).sum()),flush=True)
    save(directory/"complete.json",dict(utc=utc(),witnesses=len(cases),original_members=len(official)))


def check(root):
    paths,cases,codes,results=source(root)
    matrix=np.array(results["F_test"])
    directory=root/"verification"
    output=root/"analysis"
    witness={}
    details=[]
    for i,case in enumerate(cases):
        saved=load(directory/"witness"/f"{i+1:02d}.json")
        member=saved["member"]
        j=int(member[1:])-1
        assert digest(codes[j])==saved["hash"]
        assert saved["file"]==case["file"] and saved["case_idx"]==case["case_idx"]
        data=SPEC.load_data(paths[i])
        solution={int(k):v for k,v in saved["schedule"].items()}
        assert len(solution)==case["planes"]==data["num_planes"]
        score=float(_cfg.eval_func(**data,schedule=solution))
        assert all(math.isclose(score,x,abs_tol=1e-6,rel_tol=1e-10) for x in [
            saved["cost"],matrix[i].min(),matrix[i,j]])
        key=case["file"]+"::"+str(case["case_idx"])
        assert key not in witness
        witness[key]=dict(member=member,penalty=score,schedule=solution)
        for plane,entry in sorted(solution.items()):
            details.append(dict(file=case["file"],case_idx=case["case_idx"],member=member,
                plane_id=plane,runway=entry["runway"],landing_time=entry["landing_time"]))
    assert len(witness)==len(cases)
    save(output/"verified_schedules.json",witness)
    csvout(output/"landings.csv",details)
    plan=load(directory/"plan.json")
    official=shipped()
    assert plan["files"]==[digest(c) for c in official]
    assert [s.replace(chr(92),"/").split("/")[-1] for s in plan["paths"]]==list(witness)
    statuses=Counter()
    control=[]
    rows=[]
    for j,code in enumerate(official):
        record=load(directory/"shipped"/f"{j+1:02d}.json")
        assert record["key"]==digest(json.dumps([code,plan["paths"],plan["budget"]]))
        assert len(record["rows"])==len(cases)
        statuses.update(info["status"] for value,info in record["rows"])
        control.append([value for value,info in record["rows"]])
    base=np.array(control).T
    comp=base.min(axis=1)
    final=matrix.min(axis=1)
    for i,c in enumerate(cases):
        rows.append(dict(file=c["file"],case_idx=c["case_idx"],planes=c["planes"],runways=c["runways"],
            **{f"official_{j+1:02d}":x for j,x in enumerate(base[i])},
            official=comp[i],evolved=final[i],gain=comp[i]-final[i],verified_by=list(witness.values())[i]["member"]))
    csvout(output/"shipped_comparison.csv",rows)
    summary=dict(witnesses=len(witness),landings=len(details),official_members=len(official),
        official_statuses=dict(statuses),official_coverage=int((comp<PENALTY).sum()),official_cpi=comp.mean(),
        evolved_cpi=final.mean(),gain_pct=100*(1-final.mean()/comp.mean()),improved=int((final<comp-1e-6).sum()),
        tied=int(tied(final,comp).sum()),worse=int((final>comp+1e-6).sum()))
    assert summary["improved"]+summary["tied"]+summary["worse"]==len(cases)
    summary.update(diagnose_import(root))
    save(output/"verification.json",summary)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--workers",type=int,choices=range(1,9),default=7)
    parser.add_argument("--run",action="store_true")
    parser.add_argument("--diagnose-import",action="store_true")
    args=parser.parse_args()
    if args.run:
        run(args.root,args.workers)
    if args.diagnose_import:
        diagnose_import(args.root,True,args.workers)
    check(args.root)
