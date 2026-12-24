"""All 64 switches between mean-rank selection and Rank-MILP over six rounds.

Only the frozen development matrix enters decisions. The terminal CPI difference
is allocated across the six decisions by the exact Shapley formula.
"""
from __future__ import annotations
import argparse
from functools import lru_cache
from math import comb
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_select import INDEXES,load,save,write_rows,decide,idstr
from reproduction.ablation_stats import metrics,ref_by_case
import numpy as np


def label(i):
    return "".join("M" if (i>>t)&1 else "T" for t in range(6))


def generate(folder):
    data=folder/"data"
    D=np.asarray(load(data/"development.json")["F"])
    frozen=load(data/"choices.json")

    @lru_cache(maxsize=None)
    def decision(t,prev,rule):
        pool=list(prev)+list(range(10*t,10*t+10))
        ix,_=decide(D[:,pool],rule,10)
        return tuple(pool[j] for j in ix)

    paths=[]
    for mask in range(64):
        history=[tuple(range(10))]
        for t,r in zip(INDEXES,label(mask)):
            history.append(decision(t,history[-1],"rank_milp" if r=="M" else "top_mean"))
        paths.append(dict(mask=mask,path=label(mask),rounds=history))
    for mask,rule in ((0,"top_mean"),(63,"rank_milp")):
        for t in INDEXES:
            selected=next(row for row in frozen if row["mode"]=="rolling" and row["iteration"]==t and row["rule"]==rule)
            assert list(paths[mask]["rounds"][t])==selected["members"]
    save(data/"switch_members.json",paths)
    print("64 policy paths. Distinct pool/selector calculations",decision.cache_info().misses)


def shapley(terminal,lower=True):
    # Positive values favor switching T -> M. Each subset size gets equal total weight.
    x=np.asarray(terminal,dtype=float)
    assert x.shape[0]==64
    sign=1 if lower else -1
    impact=[]
    for t in range(6):
        marginal=np.zeros_like(x[0])
        for mask in range(64):
            if mask&(1<<t):
                continue
            m1=mask|(1<<t)
            marginal+=sign*(x[mask]-x[m1])/(6*comb(5,mask.bit_count()))
        impact.append(marginal)
    assert np.allclose(np.sum(impact,axis=0),sign*(x[0]-x[-1]),atol=1e-6)
    return np.asarray(impact)


def evaluate(folder,seeds):
    data=folder/"data"
    paths=load(data/"switch_members.json")
    D=np.array(load(data/"development.json")["F"])
    meta=load(data/"meta.json")
    cases=meta["split"]["test"]
    refs=ref_by_case(cases)
    records=[]
    summary=[]
    attribution=[]
    for seed in seeds:
        X=np.asarray(load(data/f"test_{seed}.json")["F"])
        outcomes=[]
        for idx,path in enumerate(paths):
            assert path["mask"]==idx and path["path"]==label(idx)
            chosen=path["rounds"][-1]
            best=X[:,chosen].min(1)
            outcomes.append(best)
            result=metrics(best,refs)
            row=dict(seed=seed,mask=idx,policy=path["path"],n_milp=idx.bit_count(),
                     members=idstr(chosen),dev_cpi=D[:,chosen].min(1).mean(),**result)
            records.append(row)
        A=np.array(outcomes)
        CPI=A.mean(axis=1)
        Score=np.array([r["avg_score"] for r in records[-64:]])
        Surv=np.array([r["survival"] for r in records[-64:]])
        case_phi=shapley(A)
        phi=shapley(CPI)
        score_phi=shapley(Score,False)
        survival_phi=shapley(Surv,False)
        assert np.allclose(case_phi.mean(axis=1),phi)
        for j,t in enumerate(INDEXES):
            delta=[CPI[i]-CPI[i|(1<<j)] for i in range(64) if not i&(1<<j)]
            summary.append(dict(seed=seed,iteration=t,shapley_cpi=phi[j],shapley_score=score_phi[j],
                shapley_survival_pp=100*survival_phi[j],
                only_this_path=label(1<<j),only_this_cpi=CPI[1<<j],
                only_this_gain=CPI[0]-CPI[1<<j],
                drop_this_path=label(63^(1<<j)),drop_this_cpi=CPI[63^(1<<j)],
                drop_this_loss=CPI[63^(1<<j)]-CPI[-1],
                n_gain=sum(v>1e-6 for v in delta),n_tied=sum(abs(v)<=1e-6 for v in delta),n_loss=sum(v< -1e-6 for v in delta)))
            for i,c in enumerate(cases):
                attribution.append(dict(seed=seed,iteration=t,file=c["file"],case_idx=c["case_idx"],
                    planes=c["planes"],runways=c["runways"],shapley_cost=case_phi[j,i],
                    shapley_cpi=case_phi[j,i]/len(cases)))
        print("seed",seed,"T -> M reduction",CPI[0]-CPI[-1],"allocation",np.round(phi,3))
    for name,rows in (("switch_paths",records),("switch_contribution",summary),("switch_by_case",attribution)):
        write_rows(folder/"tables"/(name+".csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    p.add_argument("--select",action="store_true",help="Recreate all 64 trajectories on development data")
    a=p.parse_args()
    if a.select:
        generate(a.folder)
    evaluate(a.folder,a.seeds)
