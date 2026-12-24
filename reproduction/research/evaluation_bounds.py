"""Zero lower-bound certificate for the original strict ordinal objective.

Only conditional selection-stage savings are estimated. A different policy
for repair checks, tie-breaking or future generation may change any live run.
"""
import argparse
from math import comb
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
from audit import HERE, DEFAULT, load, write_csv


def certificate(parents, query_new, k):
    """A first-place index certificate. Fall back if rank sum m is unattainable.

    query_new can only see the requested rows. A nonnegative loss and an
    old-before-new ordinal tie rule are essential to this shortcut.
    """
    assert parents.shape[1] == k and np.all(parents>=0)
    done=parents.min(axis=1)==0
    winners=parents.argmin(axis=1)
    rows=np.flatnonzero(~done)
    if len(rows):
        new=query_new(rows)
        assert new.shape == (len(rows),k) and np.all(new>=0)
        winners[rows]=np.column_stack((parents[rows],new)).argmin(axis=1)
    need=sorted(set(int(x) for x in winners))
    if len(need)>k:
        return None
    return winners,need,done


def run(path,out):
    meta=load(path/"data/meta.json")
    raw=load(path/"data/development.json")
    F=np.asarray(raw["F"])
    wall=np.asarray(raw["wall"], dtype=float)
    assert F.shape==(34,70) and np.all(F>=0)
    rows=[]
    for t,ids in enumerate(meta["pools"],1):
        old=ids[:10]
        new=ids[10:]
        asked=[]
        def lookup(ix):
            asked.extend(ix.tolist())
            return F[np.ix_(ix,new)]
        win,forced,skip=certificate(F[:,old],lookup,10)
        assert sorted(asked)==list(np.flatnonzero(~skip))
        # The rest of this routine is an audit using observations hidden above.
        assert np.array_equal(win,F[:,ids].argmin(axis=1))
        archived=[ids.index(j) for j in meta["groups"][t]]
        assert set(forced)<=set(archived)
        z=int(skip.sum())
        old_fixed=sum(i<10 for i in forced)
        new_fixed=len(forced)-old_fixed
        retained=[j for j in archived if j>=10]
        discarded=np.array([j not in archived for j in range(10,20)])
        saved=skip[:,None]&discarded[None,:]
        assert int(saved.sum()) == z*(10-len(retained))
        w=wall[:,new]
        assert np.isfinite(w).all()
        # A prospective deterministic completion, identical on FULL and MASKED
        # versions of the same pool, but not necessarily the historical CBC tie.
        def canonical(needed):
            rest=sorted(set(range(20))-set(needed),key=lambda j:meta["hashes"][ids[j]])
            return sorted(list(needed)+rest[:10-len(needed)])
        chosen=canonical(forced)
        assert chosen==canonical(sorted(set(F[:,ids].argmin(axis=1))))
        assert np.array_equal(F[:,[ids[j] for j in chosen]].min(1),F[:,ids].min(1))
        free=z*sum(j<10 for j in chosen)
        lo,hi=z*old_fixed,z*(10-new_fixed)
        assert lo<=saved.sum()<=hi and lo<=free<=hi
        rows.append(dict(iteration=t,zero_rows=z,k=10,cells=340,initially_unneeded=10*z,
            rank_required=len(forced),rank_optima=comb(20-len(forced),10-len(forced)),
            min_saved=lo,max_saved=hi,saved_if_archived=int(saved.sum()),
            saved_if_hash=free,hash_matches_cbc=int(chosen==sorted(archived)),
            saved_process_wall_if_archived=round(float(w[saved].sum()),4),
            all_process_wall=round(float(w.sum()),4)))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out,"evaluation_bounds",rows)
    totals={k:sum(x[k] for x in rows) for k in ("cells","initially_unneeded","min_saved",
            "max_saved","saved_if_archived","saved_if_hash","hash_matches_cbc",
            "saved_process_wall_if_archived","all_process_wall")}
    print(totals)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ablation", type=Path, default=DEFAULT)
    p.add_argument("--out", type=Path, default=HERE/"evidence")
    a=p.parse_args()
    run(a.ablation,a.out)
