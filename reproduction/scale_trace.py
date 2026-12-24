"""Check selection against original per-run logs. Write unrounded, auditable tables."""
from pathlib import Path
import sys
import numpy as np
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.scale_aircraft import load, save, digest, PENALTY
from reproduction.scale_metrics import csvout, name, tied
from reproduction.scale_posthoc import portfolios


def trace(root):
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    config=load(root/"config.json")
    split=load(root/"split.json")
    train=split["train"]
    test=split["test"]
    n=config["portfolio"]
    iters=config["iterations"]
    budget=config["budget"]
    groups=portfolios(root)
    all_logs=[load(p) for p in sorted((root/"evaluations").glob("*.json"))]
    attempts=[load(p) for p in sorted((root/"attempts").glob("*.json"))]
    initial=load(root/"initial_results.json")
    accepted=[a for a in attempts if a["ok"]]
    assert len(accepted)==n*iters
    direct=load(root/"test_results.json")
    actual_test=np.array(direct["F_test"])
    matrix=np.array(initial["F"])
    code_history=[groups[0]]
    scores=[matrix]
    pointers=[list(range(1,n+1))]
    for i in range(1,iters+1):
        pool=load(root/f"pools/{i:02d}.json")
        new=accepted[(i-1)*n:i*n]
        assert [a["code"] for a in new]==pool["new_codes"]
        assert all(a["iteration"]==i for a in new)
        assert np.array_equal(np.array(pool["F"])[:,n:],np.array([a["F"] for a in new]).T)
        code_history.append(pool["new_codes"])
        scores.append(np.array(pool["F"])[:,n:])
        pointers.append([a["last_batch"] for a in new])
    lineage=[list(range(n))]
    detail=[]
    candidates=[]
    for i in range(iters+1):
        if i:
            ix=load(root/f"pools/{i:02d}.json")["selected"]
            combined=lineage[-1]+list(range(i*n,(i+1)*n))
            lineage.append([combined[j] for j in ix])
        for j in range(n):
            cid=i*n+j
            label=f"A{cid+1:02d}"
            batch=pointers[i][j]
            data=all_logs[batch-1]["rows"]
            assert np.array_equal([r[0] for r in data],scores[i][:,j])
            statuses=Counter()
            for case,(value,info) in zip(train,data):
                statuses[info["status"]]+=1
                detail.append(dict(candidate=label,created=i,split="dev",batch=batch,
                    file=case["file"],case_idx=case["case_idx"],planes=case["planes"],runways=case["runways"],
                    objective=value,status=info["status"],elapsed=info.get("elapsed"),wall_s=info.get("wall_s")))
            candidates.append(dict(id=label,created=i,batch=batch,kept_at_birth=int(cid in lineage[i]),
                cpi=float(scores[i][:,j].mean()),ok=statuses["ok"],hard_timeout=statuses["hard_timeout"],
                timeout=statuses["timeout"],other=len(train)-sum(statuses[t] for t in ("ok","hard_timeout","timeout")),
                sha256=digest(code_history[i][j])))
    for j,b in enumerate(all_logs[-n:]):
        assert np.array_equal([e[0] for e in b["rows"]],actual_test[:,j])
        for case,(value,info) in zip(test,b["rows"]):
            detail.append(dict(candidate=f"A{lineage[-1][j]+1:02d}", created=lineage[-1][j]//n,split="test",
                batch=len(all_logs)-n+j+1,file=case["file"],case_idx=case["case_idx"],
                planes=case["planes"],runways=case["runways"],objective=value,
                status=info["status"],elapsed=info.get("elapsed"),wall_s=info.get("wall_s")))
    csvout(out/"candidate_log.csv",candidates)
    csvout(out/"per_evaluation.csv",detail)
    allF=np.column_stack(scores)
    active=[allF[:,current] for current in lineage]
    valid=np.array([f.min(axis=1)<PENALTY for f in active])
    common=valid.all(axis=0)
    strict=allF.copy()
    for i, group in enumerate(pointers):
        for j,batch in enumerate(group):
            for r,(_,info) in enumerate(all_logs[batch-1]["rows"]):
                if info.get("elapsed",0)>budget:
                    strict[r,i*n+j]=PENALTY
    rows=[]
    for i,F in enumerate(active):
        exp=load(root/f"iters/iter_{i:04d}.json")
        assert np.isclose(F.min(axis=1).mean(),exp["cpi"])
        fixed=strict[:,lineage[i]].min(axis=1)
        fitted=F.min(axis=1)
        rows.append(dict(iteration=i,raw_cpi=fitted.mean(), portfolio_valid=int(valid[i].sum()), common_cases=int(common.sum()),
             common_cpi=fitted[common].mean() if common.any() else None,
             strict_valid=int((fixed<PENALTY).sum()), strict_cpi=fixed.mean(),
             archive_cpi=allF[:,:(i+1)*n].min(axis=1).mean(),
             common_archive=allF[common,:(i+1)*n].min(axis=1).mean() if common.any() else None,
             missing=" ".join(e["file"]+"::"+str(e["case_idx"]) for e,v in zip(train,valid[i]) if not v)))
    csvout(out/"coverage.csv",rows)
    singles=allF.mean(axis=0)
    best=int(np.argmin(singles))
    audit=dict(train_size=len(train),test_size=len(test), common=int(common.sum()),
        dev_best_all_id=f"A{best+1:02d}",dev_best_all=float(singles[best]), dev_best_retained=best in lineage[-1],
        train_best_selected=[f"A{i+1:02d}" for i in lineage[-1]],
        main_dev_evaluations=int(allF.size), main_test_evaluations=int(actual_test.size),
        selected_train_cover=[int(v.sum()) for v in valid], strict_train_cover=[r["strict_valid"] for r in rows],
        unaccepted_attempts=len(attempts)-len(accepted), unique_programs=len(set(c["sha256"] for c in candidates)))
    save(out/"trace.json",audit)
    print(audit)


if __name__=="__main__":
    trace(Path(sys.argv[1]))
