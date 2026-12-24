"""Score the pre-computed selections. This module never changes the selected members."""
from __future__ import annotations
import argparse
from functools import lru_cache
import inspect
import ast
from math import comb
from pathlib import Path
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_select import (load,save,write_rows,idstr,cents,choices,all_objectives,
    minima,INDEXES,CORE,DETERMINISTIC,PENALTY,compute_rank_matrix)
from problems.aircraft_landing.spec import _cfg
import numpy as np

TOL=1e-6
DRAWS=50000
RNG=60422
FIELDS=("cpi","avg_score","survival","coverage","at_least_reference","within_one_pct")


def ref_by_case(cases):
    node=ast.parse(inspect.getsource(_cfg.norm_score))
    values=next(ast.literal_eval(x.value) for x in ast.walk(node)
        if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name) and x.targets[0].id=="optimal_scores")
    return np.array([values[x["file"]][x["case_idx"]] for x in cases],float)


def cell_values(cost,ref):
    """Fig. 2 symmetric score + two transparent threshold conventions for minimization."""
    a=np.asarray(cost,float)
    b=np.asarray(ref,float)
    valid=a<PENALTY
    assert np.all(a>=0) and np.all(b>=0)
    high=np.maximum(a,b)
    score=np.divide(np.minimum(a,b),high,out=np.ones_like(high),where=high!=0)
    score=np.where(valid,score,0.)
    # Reaching 99% of normalized score, plus better-than-reference-safe conventions.
    sr=(score>=0.99-1e-12)&valid
    directional=(a*.99<=b+1e-8)&valid
    within=(a<=b*1.01+1e-8)&valid
    return np.stack((a,score,sr,valid,directional,within),axis=-1)


def metrics(best,ref):
    a=np.asarray(best)
    return dict(zip(FIELDS,cell_values(a,ref).mean(axis=0).tolist()))


def stats_batch(v,ref):
    rows=[]
    for i in range(0,len(v),4096):
        rows.append(cell_values(v[i:i+4096],ref).mean(axis=1))
    return np.concatenate(rows)


def strict_table(raw,limit=10):
    a=np.asarray(raw["F"],float).copy()
    tm=np.asarray(raw["time"],dtype=float)
    a[(tm>limit)|~np.isfinite(tm)]=PENALTY
    return a


def with_prefix(values,prefix):
    return {prefix+"_"+key:value for key,value in values.items()}


def vals(row):
    return [int(i) for i in row["members"]]


def source(out,seeds):
    d=out/"data"
    meta=load(d/"meta.json")
    raw=load(d/"development.json")
    train=np.array(raw["F"])
    train_strict=strict_table(raw)
    tests={s:load(d/f"test_{s}.json") for s in seeds}
    test={s:np.asarray(r["F"]) for s,r in tests.items()}
    strict={s:strict_table(r) for s,r in tests.items()}
    for raw in [raw]+list(tests.values()):
        f=np.array(raw["F"])
        assert np.all(np.isfinite(f)) and f.shape[1]==70
        assert np.array_equal(np.asarray(raw["status"])=="ok",f<PENALTY)
    devref=ref_by_case(meta["split"]["train"])
    testref=ref_by_case(meta["split"]["test"])
    assert train.shape==(34,70) and all(x.shape==(15,70) for x in test.values())
    descriptions=[]
    for g,ref in (("train",devref),("test",testref)):
        for c,r in zip(meta["split"][g],ref):
            descriptions.append(dict(split=g,file=c["file"],case_idx=c["case_idx"],
                planes=c["planes"],runways=c["runways"],reference=r))
    write_rows(out/"tables/references.csv",descriptions)
    return meta,train,train_strict,devref,test,strict,testref


@lru_cache(maxsize=10)
def transition(k=10):
    # P(X=j | there are z hits among the 20 candidates), draw k without replacement.
    A=np.array([[comb(z,j)*comb(20-z,k-j)/comb(20,k) for j in range(k+1)]
                for z in range(21)])
    assert np.allclose(A.sum(1),1.)
    return A


def random_law(F,meta,mode,ref):
    """Exact expectations for uniform selection, including survivor dependence.

    For each row and each distinct cost threshold, propagate the number of
    surviving programs that meet the threshold. Difference the CDF to obtain
    the discrete distribution of the row minimum. This requires no assumption
    of independence between instances within a portfolio.
    """
    results=np.empty((7,len(F),len(FIELDS)))
    probability=transition()
    for i,row in enumerate(F):
        values=np.unique(row)
        good=row[None,:]<=values[:,None]
        value_metrics=cell_values(values,ref[i])
        state=np.eye(11)[good[:,:10].sum(1)]
        for t in range(7):
            if t:
                if mode=="matched":
                    state=probability[good[:,meta["pools"][t-1]].sum(1)]
                elif mode=="rolling":
                    add=good[:,10*t:10*(t+1)].sum(1)
                    step=probability[add[:,None]+np.arange(11)]
                    state=np.einsum("ij,ijk->ik",state,step)
                else:
                    raise ValueError(mode)
            assert np.allclose(state.sum(1),1.)
            # Differencing P(no hit) directly retains rare large penalty events.
            pmf=-np.diff(np.r_[1.,state[:,0]])
            assert pmf.min()>-1e-12 and abs(pmf.sum()-1)<1e-10
            pmf=np.maximum(0.,pmf)
            results[t,i]=pmf@value_metrics
    return results


def random_paths():
    rng=np.random.default_rng(RNG)
    path=np.empty((7,DRAWS,10),dtype=np.int16)
    path[0]=np.arange(10)
    sample=choices(10)
    for t in INDEXES:
        pool=np.column_stack((path[t-1],np.broadcast_to(np.arange(10*t,10*t+10),(DRAWS,10))))
        draw=sample[rng.integers(len(sample),size=DRAWS)]
        path[t]=np.take_along_axis(pool,draw,axis=1)
    return path


def baseline_rows(mode,meta,dev,devref,X,ref,seed,roll):
    lawD=random_law(dev,meta,mode,devref)
    lawX=random_law(X,meta,mode,ref)
    random_rows=[]
    ties=[]
    random_values={}
    for t in range(7):
        if t==0:
            pool=meta["groups"][0]
            ids=np.array(pool)[None,:]
        elif mode=="matched":
            pool=meta["pools"][t-1]
            ids=np.asarray(pool,dtype=np.int16)[choices(10)]
        else:
            ids=roll[t]
        true=X[:,meta["groups"][t]].min(axis=1)
        test_selected=metrics(true,ref)
        scores=stats_batch(minima(X,ids),ref)
        devbest=minima(dev,ids)
        dev_cpi=devbest.mean(1)
        dev_all=(devbest<PENALTY).all(1)
        expected=lawX[t].mean(0)
        expected_dev=lawD[t].mean(0)
        if t==0 or mode=="matched":
            assert np.allclose(scores.mean(0),expected,rtol=2e-9,atol=1e-6)
            assert np.isclose(dev_cpi.mean(),expected_dev[0],rtol=2e-9,atol=1e-6)
        exact=t==0 or mode=="matched"
        random_values[t]=dict(**with_prefix(dict(zip(FIELDS,expected_dev)),"dev"),
            **with_prefix(dict(zip(FIELDS,expected)),"test"))
        row=dict(mode=mode,seed=seed,iteration=t,distribution="exact" if exact else "mc",
            sample_n=len(ids),dev_all_probability=dev_all.mean(),dev_cpi_median=np.median(dev_cpi),
            test_all_probability=(scores[:,3]>=1-1e-10).mean(),**random_values[t])
        for j,field in enumerate(FIELDS):
            v=scores[:,j]
            for label,p in [("q05",.05),("q25",.25),("median",.50),("q75",.75),("q95",.95)]:
                row[field+"_"+label]=np.quantile(v,p)
            diff=(v-test_selected[field])*(-1 if field=="cpi" else 1)
            row[field+"_random_wins"]=(diff>TOL).mean()
            row[field+"_ties"]=(np.abs(diff)<=TOL).mean()
            row[field+"_milp_wins"]=(diff < -TOL).mean()
        random_rows.append(row)
        if mode=="matched" and t:
            r,v=all_objectives(dev[:,pool],10)
            # Test performance is summarized over all tied development optima.
            for name,mask in (("rank_milp",r==r.min()),("favg",v==v.min())):
                tied=scores[mask]
                record=dict(seed=seed,iteration=t,objective=name,number=len(tied),
                    fraction_milp_tie=(np.abs(tied[:,0]-test_selected["cpi"])<TOL).mean(),
                    fraction_better=(tied[:,0]<test_selected["cpi"]-TOL).mean(),
                    fraction_worse=(tied[:,0]>test_selected["cpi"]+TOL).mean())
                for j,key in enumerate(["cpi","avg_score","survival"]):
                    record.update({key+"_min":tied[:,j].min(),key+"_median":np.median(tied[:,j]),
                                   key+"_mean":tied[:,j].mean(),key+"_max":tied[:,j].max()})
                ties.append(record)
    return random_rows,ties,random_values,lawX


def outcomes(mode,tag,t,ids,seed,D,T,devref,ref):
    row=dict(mode=mode,seed=seed,iteration=t,rule=tag,members=idstr(ids))
    if ids:
        row.update(with_prefix(metrics(D[:,ids].min(1),devref),"dev"))
        row.update(with_prefix(metrics(T[:,ids].min(1),ref),"test"))
    return row


def case_table(mode,tag,t,ids,seed,test,ref,meta,exact=None):
    rows=[]
    matrix=test[:,ids] if ids else None
    for i,(c,r) in enumerate(zip(meta["split"]["test"],ref)):
        if ids:
            m=matrix[i].min()
            values=cell_values(m,r)
            winners=[ids[j] for j in range(len(ids)) if abs(matrix[i,j]-m)<TOL and m<PENALTY]
        else:
            values=exact[i]
            winners=[]
        anchor=test[i,meta["groups"][t]].min()
        rows.append(dict(mode=mode,seed=seed,iteration=t,rule=tag,file=c["file"],case_idx=c["case_idx"],
             planes=c["planes"],runways=c["runways"],reference=r,best=values[0],
             normalized=values[1],survives=values[2],feasible=values[3],winners=idstr(winners),
             rank_milp_cost=anchor,extra_cost_vs_rank=values[0]-anchor))
    return rows


def variations(folder,meta,D,devref,tests,ref):
    data=folder/"data"
    tables=folder/"tables"
    order=load(data/"permutation_members.json")
    picked=np.asarray(order["members"])
    priority_summary=[]
    paired=[]
    mid=load(data/"midrank_members.json")
    mid_results=[]
    for seed,X in tests.items():
        for row in mid:
            mid_results.append(outcomes(row["mode"],row["rule"],row["iteration"],row["members"],seed,D,X,devref,ref))
        for t in INDEXES:
            scores={}
            for j,tag in enumerate(order["rules"]):
                ids=picked[:,j,t-1]
                assert np.all(np.diff(ids,axis=1)>0)
                a=stats_batch(minima(X,ids),ref)
                b=stats_batch(minima(D,ids),devref)
                scores[tag]=a
                row=dict(seed=seed,iteration=t,rule=tag,n=len(ids),
                         dev_full=(b[:,3]==1).mean(),test_full=(a[:,3]==1).mean(),
                         dev_median_cpi=np.median(b[:,0]),test_mean_cpi=a[:,0].mean(),
                         test_mean_score=a[:,1].mean(),test_survival=a[:,2].mean(),
                         n_different=len(np.unique(ids,axis=0)))
                for label,pv in [("q05",.05),("q25",.25),("median",.5),("q75",.75),("q95",.95)]:
                    row[label+"_test_cpi"]=np.quantile(a[:,0],pv)
                priority_summary.append(row)
            for tag in ("top_mean","greedy_rank"):
                for index,field in enumerate(FIELDS[:3]):
                    d=(scores[tag][:,index]-scores["rank_milp"][:,index])*(1 if index==0 else -1)
                    paired.append(dict(seed=seed,iteration=t,vs=tag,metric=field,n=len(d),
                        rank_better=int((d>TOL).sum()),tied=int((np.abs(d)<=TOL).sum()),other_better=int((d< -TOL).sum()),
                        median_advantage=np.median(d),mean_advantage=d.mean(),
                        q05=np.quantile(d,.05),q95=np.quantile(d,.95)))
    write_rows(tables/"order_sensitivity.csv",priority_summary)
    write_rows(tables/"permutation_pairs.csv",paired)
    write_rows(tables/"midrank.csv",mid_results)


def size_audit(folder,meta,D,devref,tests,ref):
    data=folder/"data"
    rows=load(data/"choices_size.json")
    rows+= [a for a in load(data/"choices.json") if a["mode"]=="matched"]
    report=[]
    for a in rows:
        for seed,X in tests.items():
            r=outcomes("size",a["rule"],a["iteration"],a["members"],seed,D,X,devref,ref)
            r["k"]=a["k"]
            report.append(r)
    write_rows(folder/"tables/size_results.csv",report)
    size_mean=[]
    for seed in tests:
        for tag in DETERMINISTIC:
            for k in range(1,11):
                sub=[r for r in report if r["rule"]==tag and r["k"]==k and r["seed"]==seed]
                assert len(sub)==6
                size_mean.append(dict(seed=seed,rule=tag,k=k,
                    **{key:np.mean([r[key] for r in sub]) for key in sub[0] if key.startswith(("test_","dev_"))}))
    write_rows(folder/"tables/size_mean.csv",size_mean)


def robustness(meta,choice,D,Ds,devref,tests,strict,ref):
    rows=[]
    c=meta["split"]["test"]
    train_files=set(r["file"] for r in meta["split"]["train"])
    groups={"all":np.ones(len(c),dtype=bool),"exclude_shared":np.array([r["file"] not in train_files for r in c]),
            "strict_seconds":np.ones(len(c),dtype=bool),"single_runway":np.array([r["runways"]==1 for r in c]),
            "multi_runway":np.array([r["runways"]>1 for r in c])}
    for file in sorted(set(r["file"] for r in c)):
        groups["omit_"+file]=np.array([r["file"]!=file for r in c])
    for seed,x in tests.items():
        for a in choice:
            if a["iteration"]!=6:
                continue
            for name,mask in groups.items():
                assert mask.sum()
                X=strict[seed] if name=="strict_seconds" else x
                dev=Ds if name=="strict_seconds" else D
                v=outcomes(a["mode"],a["rule"],6,a["members"],seed,dev,X[mask],devref,ref[mask])
                v.update(scenario=name,n=int(mask.sum()))
                rows.append(v)
    return rows


def paired_table(records,descriptions):
    output=[]
    for mode in ("rolling","matched"):
        for seed in sorted(set(r["seed"] for r in records)):
            for t in range(7):
                group=[v for v in records if v["mode"]==mode and v["seed"]==seed and v["iteration"]==t]
                mile=next(r for r in group if r["rule"]=="rank_milp")
                for row in group:
                    if row["rule"]=="rank_milp":
                        continue
                    cases=[r for r in descriptions if r["mode"]==mode and r["seed"]==seed and r["iteration"]==t and r["rule"]==row["rule"]]
                    cost=np.array([r["extra_cost_vs_rank"] for r in cases])
                    assert len(cost)==15 and np.isclose(cost.mean(),row["test_cpi"]-mile["test_cpi"],atol=1e-6)
                    output.append(dict(mode=mode,seed=seed,iteration=t,vs=row["rule"],
                        test_cpi_rank=mile["test_cpi"],test_cpi_other=row["test_cpi"],
                        cpi_reduction_pct=100*(1-mile["test_cpi"]/row["test_cpi"]),
                        dev_cpi_reduction_pct=100*(1-mile["dev_cpi"]/row["dev_cpi"]),
                        test_score_delta=mile["test_avg_score"]-row["test_avg_score"],
                        survival_gain_pp=100*(mile["test_survival"]-row["test_survival"]),
                        milp_wins=(cost>TOL).sum(),ties=(abs(cost)<=TOL).sum(),milp_losses=(cost< -TOL).sum()))
    return output


def analyze(out,seeds):
    meta,D,Ds,devref,tests,strict,ref=source(out,seeds)
    choiceset=load(out/"data/choices.json")
    tables=out/"tables"
    all_random=[]
    all_ties=[]
    all_records=[]
    all_cases=[]
    roll=random_paths()
    for mode in ("rolling","matched"):
        for seed,X in tests.items():
            random_dist,ties,random_results,law=baseline_rows(mode,meta,D,devref,X,ref,seed,roll)
            all_random+=random_dist
            all_ties+=ties
            for t in range(7):
                for tag in DETERMINISTIC+("random",):
                    if tag=="random":
                        ids=[]
                    elif t==0:
                        ids=list(range(10))
                    else:
                        chosen=[a for a in choiceset if a["mode"]==mode and a["iteration"]==t and a["rule"]==tag]
                        assert len(chosen)==1
                        ids=chosen[0]["members"]
                    rec=outcomes(mode,tag,t,ids,seed,D,X,devref,ref)
                    if tag=="random":
                        rec.update(random_results[t])
                    all_records.append(rec)
                    all_cases+=case_table(mode,tag,t,ids,seed,X,ref,meta,law[t])
            print("Metrics",mode,seed,flush=True)
    write_rows(tables/"curves.csv",all_records)
    write_rows(tables/"test_cases.csv",all_cases)
    write_rows(tables/"pairs.csv",paired_table(all_records,all_cases))
    write_rows(tables/"random_distribution.csv",all_random)
    write_rows(tables/"tied_optima.csv",all_ties)
    write_rows(tables/"sensitivity.csv",robustness(meta,choiceset,D,Ds,devref,tests,strict,ref))
    variations(out,meta,D,devref,tests,ref)
    size_audit(out,meta,D,devref,tests,ref)
    summary=dict(primary_seed=42,seeds=list(seeds),rounds=6,portfolio=10,development=len(D),test=len(ref),
                 random_path_draws=DRAWS,draw_seed=RNG,subsets_per_pool=comb(20,10),
                 matched_subsets=6*comb(20,10),baseline_groups=meta["groups"],
                 n_observed_programs=70,
                 primary=[r for r in all_records if r["mode"]=="rolling" and r["seed"]==42 and r["iteration"]==6],
                 reused={s:sum(o!="new_test" for o in load(out/f"data/test_{s}.json")["origin"]) for s in seeds})
    save(tables/"summary.json",summary)
    for r in summary["primary"]:
        print(r["rule"],round(r["dev_cpi"],3),round(r["test_cpi"],3),
              round(r["test_avg_score"],5),round(r["test_survival"],5),round(r["test_at_least_reference"],5))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    args=p.parse_args()
    analyze(args.folder,args.seeds)
