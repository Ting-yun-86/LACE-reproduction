"""Development-only selection for the Aircraft Landing MILP ablation.

Only meta.json and development.json are read here. Data columns are stable
A01..A70 identifiers; the candidate order within a pool is the original
survivor order followed by the next ten accepted offspring.
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import sys
import os
from functools import lru_cache
from itertools import combinations
from math import comb

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
from mip import BINARY,MINIMIZE,Model,OptimizationStatus,xsum
from lace.evolution.milp_selection import milp_select
from lace.evolution.rank_matrix import compute_rank_matrix
from lace.evolution.cpi import PENALTY

CORE=("rank_milp","favg","greedy_rank","top_mean")
DETERMINISTIC=CORE+("greedy_cost",)
INDEXES=range(1,7)


def load(p):
    return json.loads(p.read_text(encoding="utf-8"))


def save(p,data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(data,allow_nan=False,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(p)


def write_rows(path,rows):
    path.parent.mkdir(exist_ok=True,parents=True)
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def idstr(a):
    return " ".join(f"A{j+1:02d}" for j in a)


def cents(F):
    scaled=F*100
    assert np.all(np.abs(scaled-np.rint(scaled))<1e-4)
    return np.rint(scaled).astype(np.int64)


def favg_select(F,k):
    """Same assignment/activation formulation as upstream, changing only objective weights."""
    m,p=F.shape
    model=Model("milp_select",sense=MINIMIZE)
    model.verbose=0
    model.max_seconds=60
    e=[model.add_var(var_type=BINARY,name=f"e[{h}]") for h in range(p)]
    c=[[model.add_var(var_type=BINARY,name=f"c[{i},{h}]") for h in range(p)] for i in range(m)]
    model.objective=xsum(float(F[i,h])*c[i][h] for i in range(m) for h in range(p))/m
    for i in range(m):
        model+=xsum(c[i][h] for h in range(p))==1,f"cov[{i}]"
        for h in range(p):
            model+=c[i][h]<=e[h],f"link[{i},{h}]"
    model+=xsum(e[h] for h in range(p))==k,"size"
    status=model.optimize()
    if status!=OptimizationStatus.OPTIMAL:
        raise RuntimeError(f"Favg status {status}")
    positions=sorted(h for h in range(p) if e[h].x is not None and e[h].x>0.5)
    assert len(positions)==k
    return positions


def greedy(weights,k):
    """Best forward marginal decrease, stable by pool index; no retroactive swaps."""
    state=np.full(len(weights),np.iinfo(np.int64).max,dtype=np.int64)
    order=[]
    for _ in range(k):
        value=np.minimum(state[:,None],weights).sum(axis=0,dtype=np.int64)
        value[order]=np.iinfo(np.int64).max
        item=int(value.argmin())
        order.append(item)
        state=np.minimum(state,weights[:,item])
    return order


def decide(F,tag,k):
    rank=compute_rank_matrix(F)
    if tag=="rank_milp":
        selected=milp_select(F,k)
    elif tag=="favg":
        selected=favg_select(F,k)
    elif tag=="top_mean":
        selected=np.argsort(rank.sum(axis=0),kind="stable")[:k].tolist()
    elif tag=="greedy_rank":
        selected=greedy(rank,k)
    elif tag=="greedy_cost":
        selected=greedy(cents(F),k)
    else:
        raise KeyError(tag)
    assert len(set(selected))==k and max(selected)<F.shape[1] and min(selected)>=0
    return sorted(selected),selected


@lru_cache(maxsize=2)
def choices(k):
    size=comb(20,k)
    return np.fromiter(combinations(range(20),k),dtype=np.dtype((np.int16,(k,))),count=size)


def minima(A,subset):
    """All portfolios x all cases, bounded peak RAM, exact integer objectives."""
    t=np.ascontiguousarray(A.T)
    best=t[subset[:,0]]
    for j in range(1,subset.shape[1]):
        np.minimum(best,t[subset[:,j]],out=best)
    return best


def all_objectives(F,k):
    subsets=choices(k)
    rank=compute_rank_matrix(F).astype(np.int16)
    raw=cents(F)
    r=np.empty(len(subsets),dtype=np.int16)
    v=np.empty(len(subsets),dtype=np.int64)
    for i in range(0,len(subsets),8192):
        s=slice(i,i+8192)
        r[s]=minima(rank,subsets[s]).sum(1)
        v[s]=minima(raw,subsets[s]).sum(1)
    return r,v


def record(F,tag,pool,k,mode,t,design,audit,forced=None,known=None):
    rank=compute_rank_matrix(F)
    costs=cents(F)
    index,order=decide(F,tag,k)
    if forced is not None:
        # Keep the true observed outcome in case of alternative optimal solutions.
        reselected=[pool[j] for j in index]
        alt=sorted(pool.index(i) for i in forced)
        assert rank[:,alt].min(1).sum()==rank[:,index].min(1).sum()
        index=alt
        order=alt
    else:
        reselected=None
    members=[pool[j] for j in index]
    best=costs[:,index].min(1)
    minrank=rank[:,index].min(1)
    newcount=len(set(members)&set(range(t*10,10*(t+1))))
    data=dict(mode=mode,iteration=t,k=k,rule=tag,pool=pool,members=members,
              add_order=[pool[j] for j in order],cbc_replayed=reselected)
    design.append(data)
    optimum_rank=optimum_cost=n_rank=n_cost=n_both=None
    if known is not None:
        r,v=known
        optimum_rank=int(r.min())
        optimum_cost=int(v.min())
        n_rank=int((r==optimum_rank).sum())
        n_cost=int((v==optimum_cost).sum())
        n_both=int(((r==optimum_rank)&(v==optimum_cost)).sum())
        if tag=="rank_milp":
            assert minrank.sum()==optimum_rank
        if tag=="favg":
            assert best.sum()==optimum_cost
    sorted_mean=np.sort(rank.sum(0))
    audit.append(dict(mode=mode,iteration=t,k=k,rule=tag,members=idstr(members),new_members=newcount,
        original_agreement=int(reselected==members) if reselected is not None else None,
        rank_sum=int(minrank.sum()),mean_best_rank=float(minrank.mean()),rank1_count=int((minrank==1).sum()),
        top_cutoff_tie=int(sorted_mean[k-1]==sorted_mean[k]),distinct_first=int(len(np.unique(rank.argmin(1)))),
        dev_cpi=best.sum()/100/len(best),dev_valid=int((best<100*PENALTY).sum()),
        dev_winners_covered=int((best==costs.min(1)).sum()),
        dev_best_of_pool=costs.min(1).sum()/100/len(best),
        optimal_rank_sum=optimum_rank,optimal_cpi=optimum_cost/(100*len(best)) if optimum_cost is not None else None,
        n_rank_optima=n_rank,n_favg_optima=n_cost,n_joint_optima=n_both))
    return members


def select(out,include_sizes=False):
    folder=out/"data"
    meta=load(folder/"meta.json")
    D=np.asarray(load(folder/"development.json")["F"])
    assert D.shape==(34,70) and meta["groups"][0]==list(range(10))
    assert not np.isnan(D).any() and np.all(D>=0)
    audit,design=[],[]
    for tag in DETERMINISTIC:
        survivors=list(range(10))
        for t in INDEXES:
            pool=survivors+list(range(t*10,t*10+10))
            forced=None
            if tag=="rank_milp":
                assert pool==meta["pools"][t-1]
                forced=meta["groups"][t]
            F=D[:,pool]
            known=all_objectives(F,10) if tag in ("rank_milp","favg") else None
            survivors=record(F,tag,pool,10,"rolling",t,design,audit,forced,known)
        print("rolling",tag,idstr(survivors),flush=True)
    diagnostics=out/"tables"
    for t in INDEXES:
        pool=meta["pools"][t-1]
        F=D[:,pool]
        rank,cost=all_objectives(F,10)
        for tag in DETERMINISTIC:
            forced=meta["groups"][t] if tag=="rank_milp" else None
            record(F,tag,pool,10,"matched",t,design,audit,forced,(rank,cost))
        print("matched",t,"rank-optimal",(rank==rank.min()).sum(),
              "Favg-optimal",(cost==cost.min()).sum(),"joint",((rank==rank.min())&(cost==cost.min())).sum(),flush=True)
    save(folder/"choices.json",design)
    write_rows(diagnostics/"selection_audit.csv",audit)
    if include_sizes:
        by_size=[]
        evidence=[]
        for t in INDEXES:
            pool=meta["pools"][t-1]
            F=D[:,pool]
            for k in range(1,10):
                known=all_objectives(F,k)
                for tag in DETERMINISTIC:
                    record(F,tag,pool,k,"size",t,by_size,evidence,known=known)
            print("size sensitivity",t,flush=True)
        save(folder/"choices_size.json",by_size)
        write_rows(diagnostics/"size_audit.csv",evidence)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    p.add_argument("--sizes",action="store_true")
    a=p.parse_args()
    select(a.out,a.sizes)
