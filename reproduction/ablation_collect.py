"""Freeze the 10 x 6 LACE observations and fill in held-out evaluations offline.

No model calls. Keep parent run read-only. Assign a stable (A01...A70)
identifier to each original candidate across all 7 snapshots.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import json
import os
import sys
import ast
from collections import Counter

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction import scale_aircraft as runner
from reproduction.scale_aircraft import load, save, digest, utc, PENALTY
import numpy as np


def identifier(j):
    return f"A{j+1:02d}"


def source_data(source, out):
    config=load(source/"config.json")
    assert (config["mock"],config["seed"],config["portfolio"],config["iterations"],config["budget"])==(False,42,10,6,10)
    assert config["manifest_hash"]==digest((ROOT/"instances.json").read_text(encoding="utf-8"))
    split=load(source/"split.json")
    assert list(runner.cases())==[split["train"],split["test"]]
    test_paths=[r["path"] for r in split["test"]]
    train_paths=[r["path"] for r in split["train"]]
    primary=load(source/"test_results.json")
    assert primary["instance_paths"]==test_paths
    codes=load(source/"initial_portfolio.json")
    dev=np.array(load(source/"initial_results.json")["F"])
    groups=[list(range(10))]
    pools=[]
    for t in range(1,7):
        info=load(source/"pools"/f"{t:02d}.json")
        codes+=info["new_codes"]
        parents=groups[-1]
        data=np.array(info["F"])
        assert np.array_equal(data[:,:10],dev[:,parents])
        dev=np.column_stack((dev,data[:,10:]))
        pool=parents+list(range(10*t,10*t+10))
        pools.append(pool)
        current=[pool[i] for i in info["selected"]]
        groups.append(current)
        assert [codes[i] for i in current]==load(source/"iters"/f"portfolio_iter_{t:04d}.json")
        assert np.array_equal(dev[:,current],np.load(source/"iters"/f"train_F_iter_{t:04d}.npy",allow_pickle=False))
    assert [codes[i] for i in groups[-1]]==load(source/"final_portfolio.json")
    hashes=[digest(c) for c in codes]
    assert len(set(hashes))==70 and dev.shape==(34,70)
    assert [[hashes[i] for i in g] for g in groups]==load(source/"posthoc/plan.json")["snapshot_hashes"]
    assert len(set(train_paths+test_paths))==49
    with (source/"analysis/candidate_log.csv").open(encoding="utf-8-sig",newline="") as f:
        candidates=list(csv.DictReader(f))
    assert [c["sha256"] for c in candidates]==hashes
    raw=[]
    for i,c in enumerate(candidates):
        d=load(source/"evaluations"/f'{int(c["batch"]):03d}.json')
        assert d["key"]==digest(json.dumps([codes[i],train_paths,10.0]))
        assert np.array_equal([a for a,b in d["rows"]],dev[:,i])
        raw.append(d["rows"])
    # The archived solver payloads are the only code eligible for replay.
    for c in codes:
        tree=ast.parse(c)
        for n in ast.walk(tree):
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                items=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module]
                if not set(items)<={"bisect","collections","math","heapq","random","time","copy","functools"}:
                    raise ValueError("Unexpected module in saved candidate")
            if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in {"eval","exec","compile","open","__import__"}:
                raise ValueError("Unexpected dynamic call")
    return config,split,codes,groups,pools,raw


def finite_details(rows):
    # Reduce to immutable solver telemetry; avoid machine paths in portable exports.
    n=len(rows[0])
    assert all(len(r)==n for r in rows)
    return dict(F=[[b[0] for b in row] for row in zip(*rows)],
                status=[[b[1]["status"] for b in row] for row in zip(*rows)],
                time=[[b[1].get("elapsed") for b in row] for row in zip(*rows)],
                wall=[[b[1].get("wall_s") for b in row] for row in zip(*rows)])


def collect(source,out,seeds,workers):
    for name in ("OPENAI_API_KEY","OPENROUTER_API_KEY"):
        os.environ.pop(name,None)
    cfg,split,codes,groups,pools,dev_detail=source_data(source,out)
    raw=out/"data"
    raw.mkdir(exist_ok=True,parents=True)
    hashes=[digest(c) for c in codes]
    test_paths=[r["path"] for r in split["test"]]
    records={name:[{k:v for k,v in c.items() if k!="path"} for c in s] for name,s in split.items()}
    meta=dict(config=cfg,source=source.name,hashes=hashes,groups=groups,pools=pools,split=records,
              dev_seed=42,indices="zero-based",workers=workers)
    if (raw/"meta.json").exists():
        assert load(raw/"meta.json")==meta
    else:
        save(raw/"meta.json",meta)
    save(raw/"development.json",finite_details(dev_detail))
    save(raw/"candidate_code.json",dict(zip(map(identifier,range(70)),codes)))
    used=set(i for g in groups for i in g)
    assert len(used)==29
    print(utc(),"Verified all 70 candidate programs and 2380 development scores.",flush=True)
    default=runner.WORKER
    try:
        for seed in seeds:
            runner.WORKER=default.replace("seed(42)",f"seed({seed})")
            cached,new=0,0
            combined=[]
            origins=[]
            for i,h in enumerate(hashes):
                if seed==42 and i in groups[-1]:
                    j=groups[-1].index(i)
                    record=load(source/"evaluations"/f"{74+j:03d}.json")
                    origin="final_test"
                elif (seed==42 and i in used) or (seed!=42 and i in groups[-1]):
                    record=load(source/"posthoc"/str(seed)/(h+".json"))
                    origin="posthoc"
                else:
                    path=out/"extra"/str(seed)/(identifier(i)+".json")
                    runner.parallel_batch(codes[i],test_paths,10,workers,path)
                    record=load(path)
                    origin="new_test"
                # run_lace parses --T-max as float; the post-hoc launcher used config's integer.
                serialized_budget=10.0 if origin=="final_test" else 10
                assert record["key"]==digest(json.dumps([codes[i],test_paths,serialized_budget]))
                assert len(record["rows"])==15 and all(record["rows"])
                combined.append(record["rows"])
                origins.append(origin)
                cached+=int(origin!="new_test")
                new+=int(origin=="new_test")
                if origin=="new_test":
                    print(utc(),seed,identifier(i),"additional",new,"valid",sum(r[0]<PENALTY for r in record["rows"]),flush=True)
            obj=finite_details(combined)
            obj.update(seed=seed,origin=origins)
            ft=np.array(obj["F"])
            if seed==42:
                for t,g in enumerate(groups):
                    prior=load(source/"posthoc"/f"test_iter_{t:04d}.json")["F"]
                    assert np.array_equal(ft[:,g],prior)
                assert np.array_equal(ft[:,groups[-1]],load(source/"test_results.json")["F_test"])
            else:
                assert np.array_equal(ft[:,groups[-1]],load(source/"posthoc"/f"final_seed_{seed}.json")["F"])
            assert np.all(np.isfinite(ft)) and ft.shape==(15,70)
            save(raw/f"test_{seed}.json",obj)
            print(utc(),"Finished",seed,cached,"reused",new,"new",Counter(s for row in obj["status"] for s in row),flush=True)
    finally:
        runner.WORKER=default


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,choices=[42,43,44],default=[42])
    p.add_argument("--workers",type=int,choices=range(1,9),default=7)
    args=p.parse_args()
    assert args.source.resolve()!=args.output.resolve()
    collect(args.source,args.output,args.seeds,args.workers)
