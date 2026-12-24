"""Nested file holdout probe with the original six *fixed* parent sets.

This checks the predictability of parent performance only. The parent programs
were evolved on the whole development set, so this cannot assess independent
evolution, LLM crossover or generalization to a new problem.
"""
import argparse
from itertools import combinations
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import (DEFAULT, HERE, PENALTY, load, losses, write_csv, compute_rank_matrix)
import numpy as np

RULES = ["uniform","official","stable_gain","equal_distance","gain","cv_gain"]


def choose_rules(X,train,losses_a,losses_b):
    """One stump for each pair. Canonical order and deterministic tie breaks."""
    n = len(X)
    masks=[np.zeros(n,dtype=bool),np.ones(n,dtype=bool)]
    for j in range(X.shape[1]):
        levels=np.unique(X[train,j])
        for lo,hi in zip(levels,levels[1:]):
            left=X[:,j] <= (lo+hi)/2
            masks.extend((~left,left))
    take_b=np.array(masks,dtype=int)
    values=losses_a[train].sum(0)+take_b[:,train]@(losses_b[train]-losses_a[train])
    return take_b[values[:2].argmin(0)].T, take_b[values.argmin(0)].T


def evaluate(X,train,held,a,b):
    constant,stump = choose_rules(X,train,a,b)
    return [np.where(z[held],b[held],a[held]) for z in (constant,stump)]


def scores(X,files,train,ranks,pair_a,pair_b,raw_a,raw_b):
    """All weights are fitted without seeing the outer file's performance."""
    def gap(a,b):
        return (np.minimum(a[train].sum(0),b[train].sum(0))
                - np.minimum(a[train],b[train]).sum(0))
    p = dict(uniform=np.ones(raw_a.shape[1]),
             official=np.abs(ranks[:,pair_a]-ranks[:,pair_b])[train].sum(0),
             stable_gain=gap(ranks[:,pair_a],ranks[:,pair_b]),
             equal_distance=np.abs(raw_a-raw_b)[train].sum(0),
             gain=gap(raw_a,raw_b))
    delta=np.zeros(raw_a.shape[1],dtype=float)
    for inner in np.unique(files[train]):
        mask = train & (files==inner)
        assert not np.any(mask & ~train)
        fixed,stump = evaluate(X, train & ~mask, mask, raw_a,raw_b)
        delta+=(fixed-stump).sum(0)
    p["cv_gain"] = np.maximum(delta,0.)
    assert list(p)==RULES and all((v>=0).all() for v in p.values())
    return p


def run(path, out):
    d=path/"data"
    meta=load(d/"meta.json")
    D=np.array(load(d/"development.json")["F"])
    cases=meta["split"]["train"]
    X=np.array([[c["planes"],c["runways"]] for c in cases])
    files=np.array([c["file"] for c in cases])
    result=[]
    for t,G in enumerate(meta["groups"][:-1],1):
        # Use the same ordering in tied rule decisions, regardless of column order.
        parents=sorted(range(len(G)),key=lambda j:meta["hashes"][G[j]])
        i,j=np.array(list(combinations(parents,2))).T
        F=D[:,G]
        ranks=compute_rank_matrix(F)
        L=np.rint(losses(F)*10).astype(int)
        a,b=L[:,i],L[:,j]
        for outer in sorted(set(files)):
            held=files==outer
            train=~held
            weights=scores(X,files,train,ranks,i,j,a,b)
            fixed,stump=evaluate(X,train,held,a,b)
            oracle=np.minimum(a[held],b[held])
            assert (fixed>=oracle).all() and (stump>=oracle).all()
            for rule,v in weights.items():
                fallback=int(not v.sum())
                w=v/v.sum() if not fallback else np.ones(len(v))/len(v)
                assert np.isclose(w.sum(),1)
                def mean(q):
                    return float(q.mean(0)@w/10)
                result.append(dict(iteration=t,omitted_file=outer,n=int(held.sum()),policy=rule,
                    uniform_fallback=fallback,constant=mean(fixed),stump=mean(stump),oracle=mean(oracle),
                    change=mean(fixed-stump),loss_to_oracle=mean(stump-oracle),
                    failed_route=float((stump==10).mean(0)@w),
                    failed_oracle=float((oracle==10).mean(0)@w)))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out,"nested_folds",result)
    stats=[]
    for key in RULES:
        selected=[r for r in result if r["policy"]==key]
        assert len(selected)==54
        for by_case in (True,False):
            w=[e["n"] if by_case else 1 for e in selected]
            means={k:float(np.average([r[k] for r in selected],weights=w)) for k in (
                "constant","stump","oracle","change","loss_to_oracle","failed_route","failed_oracle")}
            rec=dict(policy=key,aggregation="case" if by_case else "file",n_folds=len(w),
                      uniform_fallback=sum(r["uniform_fallback"] for r in selected),**means)
            stats.append(rec)
            print(key,rec["aggregation"],rec["uniform_fallback"],*(round(v,6) for v in means.values()))
    write_csv(out,"nested_summary",stats)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation",type=Path,default=DEFAULT)
    p.add_argument("--out",type=Path,default=HERE/"evidence")
    args=p.parse_args()
    run(args.ablation,args.out)
