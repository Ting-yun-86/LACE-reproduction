"""Paired candidate-order and equal-rank sensitivity analysis. Development only."""
from pathlib import Path
import sys
import argparse
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_select import (load,save,write_rows,milp_select,compute_rank_matrix,
    favg_select,greedy,cents,idstr,INDEXES)

RULES=("rank_milp","top_mean","greedy_rank")
SEED=24513


def doubled_midranks(costs):
    # twice [1 + (# strictly better) + ((# tied) - 1) / 2]
    vals=cents(costs)
    a=vals[:,:,None]
    b=vals[:,None,:]
    r=1+2*(b<a).sum(2)+(b==a).sum(2)
    assert np.all(r.sum(1)==r.shape[1]*(r.shape[1]+1))
    return r


def pick(F,mode,rule,n=10):
    ranks=compute_rank_matrix(F) if mode=="permute" else doubled_midranks(F)
    if rule=="rank_milp":
        ix=milp_select(F,n) if mode=="permute" else favg_select(ranks,n)
    elif rule=="top_mean":
        ix=np.argsort(ranks.sum(axis=0),kind="stable")[:n].tolist()
    elif rule=="greedy_rank":
        ix=greedy(ranks,n)
    else:
        raise ValueError(rule)
    assert len(set(ix))==n
    return ix


def execute(out,repeat):
    data=out/"data"
    meta=load(data/"meta.json")
    f=np.asarray(load(data/"development.json")["F"])
    logs=[]
    for t,pool in enumerate(meta["pools"],1):
        cost=cents(f[:,pool])
        winners=(cost==cost.min(1)[:,None]).sum(1)
        logs.append(dict(iteration=t,shared_wins=int(sum(winners>1)),all_equal=int(sum(winners==20)),
                    mean_distinct_cost=np.mean([len(set(a)) for a in cost]),
                    mean_best_tie_size=winners.mean(),n_winners_first=int(len(np.unique(cost.argmin(1))))))
    write_rows(out/"tables/tie_counts.csv",logs)
    mid=[]
    for mode in ("rolling","matched"):
        for rule in RULES:
            previous=list(range(10))
            for t in INDEXES:
                pool=previous+list(range(t*10,t*10+10)) if mode=="rolling" else meta["pools"][t-1]
                ix=pick(f[:,pool],"midrank",rule)
                previous=sorted(pool[j] for j in ix)
                mid.append(dict(mode=mode,rule=rule,iteration=t,members=previous,pool=pool))
    save(data/"midrank_members.json",mid)
    # Use a common order vector per replicate for all rules and rounds.
    rng=np.random.default_rng(SEED)
    priorities=np.asarray([rng.permutation(70) for _ in range(repeat)])
    picked=np.empty((repeat,len(RULES),6,10),dtype=np.int16)
    for i,key in enumerate(priorities):
        for j,rule in enumerate(RULES):
            previous=list(range(10))
            for t in INDEXES:
                pool=previous+list(range(t*10,t*10+10))
                pool=sorted(pool,key=lambda idx:key[idx])
                ix=pick(f[:,pool],"permute",rule)
                previous=sorted(pool[z] for z in ix)
                picked[i,j,t-1]=previous
        if i%32==31:
            print("Verified priority permutations",i+1,"of",repeat,flush=True)
    save(data/"permutation_members.json",dict(seed=SEED,replicates=repeat,rules=list(RULES),
            priorities=priorities.tolist(),members=picked.tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--repeat",type=int,default=256)
    a=p.parse_args()
    execute(a.folder,a.repeat)
