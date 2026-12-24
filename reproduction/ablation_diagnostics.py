"""Post-selection diagnostics. All membership decisions are already frozen."""
from __future__ import annotations
from pathlib import Path
import sys
import argparse
from math import comb

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_stats import (load,save,write_rows,metrics,ref_by_case,FIELDS,
        strict_table,random_law,transition,cell_values,random_paths,minima,TOL,INDEXES,DETERMINISTIC,
        idstr,compute_rank_matrix,PENALTY)
import numpy as np

def condition_on_member(F,ref,meta,member):
    """Exact rolling final distribution given that one specified candidate survives.

    If a member is retained, all rounds from birth on must include it. Conditional
    on including it, sample nine out of the other nineteen. Subtract this branch
    from the unconditional distribution for the complementary event.
    """
    born=member//10
    p=0.5**(7-max(1,born))
    kernel=np.array([[comb(z,j)*comb(19-z,9-j)/comb(19,9) for j in range(10)] for z in range(20)])
    assert np.allclose(kernel.sum(1),1)
    output=np.zeros((len(F),len(FIELDS)))
    for i,row in enumerate(F):
        values=np.unique(row)
        hit=row[None,:]<=values[:,None]
        state=np.eye(11)[hit[:,:10].sum(1)]
        forced=hit[:,member].astype(int)
        for t in INDEXES:
            add=hit[:,t*10:(t+1)*10].sum(1)
            if t<born:
                step=transition()[add[:,None]+np.arange(11)]
                state=np.einsum("ij,ijk->ik",state,step)
            else:
                # If the probe was present at t-1, states inconsistent with that
                # fact have zero probability. Clip only those unused indices.
                count=add[:,None]+np.arange(11)-forced[:,None]
                invalid=(count<0)|(count>19)
                assert not state[invalid].any()
                reduced=np.einsum("ij,ijk->ik",state,kernel[np.clip(count,0,19)])
                state=np.zeros((len(values),11))
                state[forced==1,1:]=reduced[forced==1]
                state[forced==0,:10]=reduced[forced==0]
        prob=-np.diff(np.r_[1.,state[:,0]])
        assert prob.min()>-1e-12 and abs(prob.sum()-1)<1e-10
        output[i]=np.maximum(prob,0.)@cell_values(values,ref[i])
    marginal=random_law(F,meta,"rolling",ref)[-1]
    other=(marginal-p*output)/(1-p)
    assert np.all(other>=-1e-6) and np.all(other[:,1:]<1+1e-8)
    return p,output,other


def run(out,seeds):
    d=out/"data"
    table=out/"tables"
    meta=load(d/"meta.json")
    D=np.array(load(d/"development.json")["F"])
    cases=meta["split"]["test"]
    ref=ref_by_case(cases)
    archives=load(d/"choices.json")
    holdback=set(x["file"] for x in meta["split"]["train"])
    clean=np.array([e["file"] not in holdback for e in cases])
    random_metrics=[]
    conditions=[]
    probes=[]
    diffs=[]
    roles=[]
    times=[]
    compare=[]
    sizes=[]
    trajectories=random_paths()
    for seed in seeds:
        raw=load(d/f"test_{seed}.json")
        T=np.array(raw["F"])
        nominal=strict_table(raw)
        for label,mat,mask in [
            ("official",T,np.ones(len(cases),dtype=bool)),
            ("strict_seconds",nominal,np.ones(len(cases),dtype=bool)),
            ("exclude_shared",T,clean),
            ("single_runway",T,np.array([x["runways"]==1 for x in cases])),
            ("multi_runway",T,np.array([x["runways"]>1 for x in cases]))]:
            for mode in ("rolling","matched"):
                expectation=random_law(mat,meta,mode,ref)[-1][mask].mean(0)
                for tag in list(DETERMINISTIC)+["random"]:
                    if tag=="random":
                        values=dict(zip(FIELDS,expectation))
                    else:
                        ids=next(r["members"] for r in archives if r["mode"]==mode and r["iteration"]==6 and r["rule"]==tag)
                        values=metrics(mat[:,ids].min(1)[mask],ref[mask])
                    random_metrics.append(dict(seed=seed,mode=mode,scenario=label,rule=tag,n=int(mask.sum()),**values))
        random_final_test=minima(T,trajectories[6]).mean(1)
        for member in (53,51,55):
            p,yes,no=condition_on_member(T,ref,meta,member)
            hit=(trajectories[-1]==member).any(1)
            assert abs(p-hit.mean())<.015
            for branch,incidence,expect,selected in (("present",p,yes,hit),("absent",1-p,no,~hit)):
                conditions.append(dict(seed=seed,probe=idstr([member]),condition=branch,
                    probability=incidence,**dict(zip(FIELDS,expect.mean(0))),
                    simulated_cpi=random_final_test[selected].mean(),simulated_n=int(selected.sum())))
            for i,c in enumerate(cases):
                if c["runways"]==1:
                    probes.append(dict(seed=seed,probe=idstr([member]),file=c["file"],case_idx=c["case_idx"],
                        with_member_expected=yes[i,0],without_member_expected=no[i,0],
                        realized_cost=T[i,member],status=raw["status"][i][member],elapsed=raw["time"][i][member]))
        for entry in archives:
            if entry["iteration"]!=6 or entry["mode"]!="rolling":
                continue
            ix=entry["members"]
            f=T[:,ix]
            runt=np.asarray(raw["time"],float)[:,ix]
            wall=np.asarray(raw["wall"],float)[:,ix]
            times.append(dict(seed=seed,rule=entry["rule"],valid=int((f<PENALTY).sum()),
                              over_budget_valid=int(((runt>10)&(f<PENALTY)).sum()),
                              mean_aggregate_wall=wall.sum(1).mean() if np.isfinite(wall).all() else None,
                              mean_aggregate_solve=runt.sum(1).mean() if np.isfinite(runt).all() else None,
                              missing_elapsed=int((~np.isfinite(runt)).sum())))
            anchor=T[:,meta["groups"][-1]].min(1)
            best=f.min(1)
            for i,c in enumerate(cases):
                delta=best[i]-anchor[i]
                if abs(delta)>TOL:
                    winners=[ix[j] for j in np.flatnonzero(abs(f[i]-best[i])<TOL)]
                    orig=[j for j in meta["groups"][-1] if abs(T[i,j]-anchor[i])<TOL]
                    diffs.append(dict(seed=seed,vs=entry["rule"],file=c["file"],case_idx=c["case_idx"],
                        planes=c["planes"],runways=c["runways"],rank_milp=anchor[i],other=best[i],
                        milp_winners=idstr(orig),other_winners=idstr(winners),reduction=delta,delta_cpi=delta/len(T)))
        for t,pool in enumerate(meta["pools"],1):
            f=D[:,pool]
            r=compute_rank_matrix(f)
            current=meta["groups"][t]
            X=T[:,pool]
            for j,idx in enumerate(pool):
                dev_best=abs(f[:,j]-f.min(1))<TOL
                test_best=(abs(X[:,j]-X.min(1))<TOL)&(X[:,j]<PENALTY)
                roles.append(dict(seed=seed,iteration=t,member=idstr([idx]),selected=int(idx in current),
                    dev_feasible=int((f[:,j]<PENALTY).sum()),dev_first=int((r[:,j]==1).sum()),
                    dev_cost_wins=int(dev_best.sum()),dev_unique=int((dev_best&(np.delete(f,j,1).min(1)>f[:,j]+TOL)).sum()),
                    mean_rank=r[:,j].mean(),test_valid=int((X[:,j]<PENALTY).sum()),test_wins=int(test_best.sum()),
                    test_unique=int((test_best&(np.delete(X,j,1).min(1)>X[:,j]+TOL)).sum()),
                    if_added_gain=np.maximum(0,T[:,current].min(1)-X[:,j]).mean()))
        # A full size-curve random comparator for independent 20-candidate pools.
        for k in range(1,11):
            selected_metric=[]
            for pool in meta["pools"]:
                ordered=np.sort(T[:,pool],axis=1)
                prob=np.array([comb(19-j,k-1) for j in range(20)])/comb(20,k)
                assert abs(prob.sum()-1)<1e-10
                values=cell_values(ordered,ref[:,None])
                selected_metric.append(np.einsum("ijk,j->ik",values,prob).mean(0))
            sizes.append(dict(seed=seed,k=k,**dict(zip(FIELDS,np.array(selected_metric).mean(0)))))
        # Verify a simple, interpretable time aggregate over all post-initial rounds.
        for mode in ("matched","rolling"):
            for name in list(DETERMINISTIC)+["random"]:
                if name=="random":
                    values=random_law(T,meta,mode,ref)[1:].mean(1)
                else:
                    entries=sorted([r for r in archives if r["rule"]==name and r["mode"]==mode],key=lambda x:x["iteration"])
                    values=np.asarray([cell_values(T[:,r["members"]].min(axis=1),ref).mean(0) for r in entries])
                compare.append(dict(seed=seed,mode=mode,rule=name,
                    **dict(zip(FIELDS,values.mean(0))),best_round=int(values[:,0].argmin()+1),
                    best_cpi=values[:,0].min(),last_cpi=values[-1,0]))
    for fname,rows in (("scenario_summary",random_metrics),("conditional_random",conditions),
            ("key_members",probes),("differences",diffs),("roles",roles),("effort",times),
            ("six_round_mean",compare),("size_random",sizes)):
        write_rows(table/(fname+".csv"),rows)
    print("Post-selection checks complete for seeds",seeds)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--seeds",nargs="+",type=int,default=[42,43,44])
    args=p.parse_args()
    run(args.folder,args.seeds)
