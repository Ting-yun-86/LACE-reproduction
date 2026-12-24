"""Pair tie-handling controls within the same 256 priority draws.

Membership generation is development-only. New-first reverses the arrival
batches, leaving priority within a batch unchanged. Reordered columns can
also change which tied optimum CBC returns, so report a sensitivity check.
"""
from __future__ import annotations
from pathlib import Path
from functools import lru_cache
import argparse
import sys
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_order import RULES,pick
from reproduction.ablation_select import INDEXES,load,save,write_rows
from reproduction.ablation_stats import minima,TOL,stats_batch,ref_by_case,PENALTY

ARMS=("older_first","newer_first","midrank")
COMPARISONS=("top_mean","greedy_rank")


def sort_pool(pool,key,arm):
    if arm in ("mixed","midrank"):
        return tuple(sorted(pool,key=lambda i:int(key[i])))
    if arm not in ("older_first","newer_first"):
        raise ValueError(arm)
    d=1 if arm=="older_first" else -1
    return tuple(sorted(pool,key=lambda i:(d*(i//10),int(key[i]))))


def select(folder):
    data=folder/"data"
    D=np.asarray(load(data/"development.json")["F"])
    records=load(data/"permutation_members.json")
    assert records["rules"]==list(RULES)
    keys=np.asarray(records["priorities"])
    assert np.all(np.sort(keys,axis=1)==np.arange(70))
    trials=len(keys)
    assert trials==records["replicates"]==256
    saved={}

    @lru_cache(maxsize=None)
    def solve(pool,mode,rule):
        ix=pick(D[:,pool],mode,rule)
        return tuple(sorted(pool[j] for j in ix))

    for arm in ARMS:
        mode="midrank" if arm=="midrank" else "permute"
        ids=np.empty((trials,len(RULES),6,10),dtype=np.int16)
        for i,key in enumerate(keys):
            for j,rule in enumerate(RULES):
                prev=tuple(range(10))
                for t in INDEXES:
                    pool=sort_pool(prev+tuple(range(t*10,10*(t+1))),key,arm)
                    prev=solve(pool,mode,rule)
                    assert len(set(prev))==10 and set(prev)<=set(pool)
                    ids[i,j,t-1]=prev
            if (i+1)%64==0:
                print(arm,i+1,"/",trials,flush=True)
        saved[arm]=ids.tolist()
    save(data/"priority_members.json",dict(seed=records["seed"],replicates=trials,
        rules=records["rules"],arms=saved))


def describe(folder):
    data=folder/"data"
    D=np.asarray(load(data/"development.json")["F"])
    meta=load(data/"meta.json")
    base=load(data/"permutation_members.json")
    more=load(data/"priority_members.json")
    assert all(base[k]==more[k] for k in ("seed","replicates","rules"))
    n=base["replicates"]
    arms=dict(mixed=base["members"],**more["arms"])
    trials=[]
    groups=[]
    paired=[]
    contrasts=[]
    testref=ref_by_case(meta["split"]["test"])
    for s in (42,43,44):
        F=np.asarray(load(data/f"test_{s}.json")["F"])
        differences={}
        for arm,choices in arms.items():
            selected=np.asarray(choices)
            assert selected.shape==(n,len(RULES),6,10)
            assert (np.diff(selected,axis=-1)>0).all()
            costs={}
            for j,rule in enumerate(RULES):
                ids=selected[:,j]
                best=minima(F,ids[:,-1])
                dev=minima(D,ids[:,-1])
                scores=stats_batch(best,testref)
                values=costs[rule]=scores[:,0]
                added=np.sum(ids//10==np.arange(1,7)[None,:,None],axis=2)
                assert added.shape==(n,6)
                initial=np.sum(ids[:,-1]<10,axis=1)
                groups.append(dict(seed=s,priority=arm,rule=rule,n=n,
                    cpi_mean=np.mean(values),cpi_median=np.median(values),
                    test_score_mean=scores[:,1].mean(),test_full=np.mean(scores[:,3]==1),
                    dev_full=np.mean((dev<PENALTY).all(axis=1)),dev_median=np.median(dev.mean(1)),
                    mean_new_per_round=added.mean(),mean_original_members=initial.mean(),
                    mean_rounds_3_to_6_additions=added[:,2:].sum(1).mean(),
                    no_additions_after_round_2=int(np.sum(added[:,2:].sum(1)==0)),
                    unique_terminal_portfolios=len(np.unique(ids[:,-1],axis=0))))
            for other in COMPARISONS:
                diff=costs[other]-costs["rank_milp"]
                differences[arm,other]=diff
                paired.append(dict(seed=s,priority=arm,vs=other,n=n,
                    rank_better=int((diff>TOL).sum()),tied=int((abs(diff)<=TOL).sum()),
                    other_better=int((diff< -TOL).sum()),mean_gain=diff.mean(),
                    q05=np.quantile(diff,.05),median_gain=np.median(diff),q95=np.quantile(diff,.95)))
                for i,advantage in enumerate(diff):
                    trials.append(dict(seed=s,priority=arm,vs=other,draw=i+1,
                        rank_cpi=costs["rank_milp"][i],other_cpi=costs[other][i],gain=advantage))
        for other in COMPARISONS:
            for a,b in (("older_first","newer_first"),("older_first","mixed"),("mixed","midrank")):
                diff=differences[a,other]-differences[b,other]
                contrasts.append(dict(seed=s,vs=other,first=a,second=b,n=n,
                    larger=int((diff>TOL).sum()),tied=int((abs(diff)<=TOL).sum()),
                    smaller=int((diff< -TOL).sum()),mean_change=diff.mean(),median_change=np.median(diff)))
        print(s,[(x["priority"],x["rank_better"],x["tied"],x["other_better"],round(x["mean_gain"],3),
                   round(x["median_gain"],3)) for x in paired if x["seed"]==s and x["vs"]=="top_mean"],flush=True)
    for name,rows in (("priority_groups",groups),("priority_pairs",paired),("priority_trials",trials),
                      ("priority_contrasts",contrasts)):
        write_rows(folder/"tables"/(name+".csv"),rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--select",action="store_true",help="Rebuild development-only trajectories")
    args=p.parse_args()
    if args.select:
        select(args.folder)
    describe(args.folder)
