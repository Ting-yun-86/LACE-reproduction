"""Audit the experiment, enumerate all 1,023 final subsets, export analysis tables."""
from collections import Counter
from itertools import combinations
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lace.evolution.cpi import compute_cpi, PENALTY
from lace.evolution.rank_matrix import compute_rank_matrix, complementarity_score
from reproduction.scale_aircraft import load, save, digest
from reproduction.scale_posthoc import portfolios


def csvout(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        wr = csv.DictWriter(out, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def name(i):
    return f"H{i+1:02d}"


def change(base, new):
    return 100*(base-new)/base if base else None


def tied(x, y):
    return np.isclose(x, y, atol=1e-6, rtol=1e-10)


def metrics(F):
    best = np.min(F, axis=1)
    valid = best < PENALTY
    avg = F.mean(axis=0)
    single = int(avg.argmin())
    return dict(cpi=compute_cpi(F), valid=int(valid.sum()), uncovered=int((~valid).sum()),
                valid_only=float(best[valid].mean()) if valid.any() else None,
                best_single=name(single), best_single_cpi=float(avg[single]),
                gain_vs_best=change(float(avg[single]), compute_cpi(F)))


def verify_rank_choice(pool, selected):
    # Certify minimum total best rank; if not all front ranks are covered,
    # enumerate C(20, 10) portfolios in bounded-memory chunks.
    rank = compute_rank_matrix(pool)
    chosen = int(rank[:, selected].min(axis=1).sum())
    optimum = chosen
    if chosen > len(pool):
        from itertools import islice
        options = combinations(range(pool.shape[1]), len(selected))
        while chunk := list(islice(options, 1500)):
            val = rank.T[np.asarray(chunk)].min(axis=1).sum(axis=1).min()
            optimum = min(optimum, int(val))
    return chosen, optimum


def audit_search(root):
    groups = portfolios(root)
    n = len(groups[0])
    dev = [np.array(load(root/"initial_results.json")["F"])]
    ids = [[f"A{i+1:02d}" for i in range(n)]]
    logs = []
    candidates = list(groups[0])
    fixed = load(root/"history.json")
    assert len(fixed)+1 == len(groups)
    for i, g in enumerate(groups):
        step = load(root/f"iters/iter_{i:04d}.json")
        if i:
            assert fixed[i-1] == step
            pool = load(root/f"pools/{i:02d}.json")
            ix = pool["selected"]
            matrix = np.array(pool["F"])
            assert len(set(ix)) == n and ix == step["selected_indices_in_pool"]
            assert np.array_equal(matrix[:,:n], dev[-1])
            all_codes = groups[i-1]+pool["new_codes"]
            candidates += pool["new_codes"]
            labels = ids[-1]+[f"A{i*n+j+1:02d}" for j in range(n)]
            assert [all_codes[j] for j in ix] == g
            ids.append([labels[j] for j in ix])
            saved = np.load(root/f"iters/train_F_iter_{i:04d}.npy", allow_pickle=False)
            assert np.array_equal(saved, matrix[:,ix])
            dev.append(saved)
            rank_sum, optimal = verify_rank_choice(matrix, ix)
        else:
            rank_sum, optimal = None, None
        assert math.isclose(compute_cpi(dev[i]),step["cpi"])
        logs.append(dict(iteration=i, members=" ".join(ids[i]), new_count=step.get("new_count_from_pool",n),
            rank_sum=rank_sum, min_rank_sum=optimal, discarded=step.get("discarded",0),
            **{f"O{k}": step.get("op_usage",{}).get(f"O{k}",0) for k in range(1,6)},
            **{f"O{k}": step.get("repair_stats",{}).get(f"o{k}_calls",0) for k in [6,7]}))
    assert groups[-1]==load(root/"final_portfolio.json")
    assert len(candidates)==n*len(groups)
    if not load(root/"config.json")["mock"]:
        assert len(candidates)==70 and n==10
    return groups,dev,ids,logs,candidates


def combinations_table(dev, test):
    records = []
    size_curve = []
    for k in range(1,dev.shape[1]+1):
        rows=[]
        for subset in combinations(range(dev.shape[1]), k):
            train = dev[:,subset]
            evaluate = test[:,subset]
            rows.append(dict(size=k, members=" ".join(map(name, subset)),
                             dev_cpi=compute_cpi(train), test_cpi=compute_cpi(evaluate),
                             dev_valid=int((train.min(axis=1)<PENALTY).sum()),
                             test_valid=int((evaluate.min(axis=1)<PENALTY).sum())))
        records.extend(rows)
        fit=min(rows,key=lambda r:r["dev_cpi"])
        oracle=min(rows,key=lambda r:r["test_cpi"])
        size_curve.append(dict(k=k, selected_on_dev=fit["members"], dev_cpi=fit["dev_cpi"],
                               test_of_dev_choice=fit["test_cpi"],
                               test_oracle=oracle["members"], test_oracle_cpi=oracle["test_cpi"]))
    return records, size_curve


def evaluate_group(F, idx):
    main=metrics(F)
    best=F.min(axis=1)
    index=int(F.mean(axis=0).argmin())
    for tag, i in (("fixed",idx), ("oracle",index)):
        baseline=F[:, i]
        improv=(~tied(best,baseline)) & (best<baseline)
        main.update({tag+"_id": name(i), tag+"_cpi":float(baseline.mean()),
                     tag+"_gain":change(float(baseline.mean()),main["cpi"]),
                     tag+"_improved_cases":int(improv.sum()),tag+"_feasible":int((baseline<PENALTY).sum())})
    return main


def analyze(root):
    assert (root/"complete.json").is_file() and (root/"posthoc/complete.json").is_file()
    out=root/"analysis"
    out.mkdir(exist_ok=True)
    load_config=load(root/"config.json")
    split=load(root/"split.json")
    train,held=split["train"],split["test"]
    assert not set(r["path"] for r in train)&set(r["path"] for r in held)
    trainfiles={r["file"] for r in train}
    clean=np.array([r["file"] not in trainfiles for r in held])
    groups,dev,ids,logs,candidates = audit_search(root)
    test=[np.array(load(root/f"posthoc/test_iter_{i:04d}.json")["F"]) for i in range(len(groups))]
    raw=load(root/"test_results.json")
    assert np.array_equal(test[-1],raw["F_test"]) and math.isclose(compute_cpi(test[-1]),raw["cpi_test"])
    assert raw["instance_paths"] == [x["path"] for x in held]
    csvout(out/"selection.csv",logs)
    assert all(x["rank_sum"]==x["min_rank_sum"] for x in logs[1:]), "Nonoptimal rank selection"
    n=len(groups[-1])
    for j, code in enumerate(groups[-1]):
        dest=out/"algorithms"/(name(j)+".py")
        dest.parent.mkdir(exist_ok=True)
        compile(code,str(dest),"exec")
        dest.write_text(code, encoding="utf-8", newline="")
    progression=[]
    case_rows=[]
    for i in range(len(groups)):
        d,t=dev[i],test[i]
        assert d.shape==(len(train),n) and t.shape==(len(held),n)
        record=dict(iteration=i, new_members=logs[i]["new_count"])
        for label,entries,mat in [("dev",train,d),("test",held,t)]:
            record.update({label+"_"+k:v for k,v in metrics(mat).items()})
            for entry,row in zip(entries,mat):
                case_rows.append(dict(iteration=i, group=label, file=entry["file"], index=entry["case_idx"],
                        planes=entry["planes"], runways=entry["runways"],
                        **dict(zip(map(name, range(n)),row)), best=row.min(),
                        winners=" ".join(name(j) for j in np.flatnonzero(tied(row,row.min()) & (row<PENALTY)))))
        record["test_of_dev_single"]=float(t[:, d.mean(axis=0).argmin()].mean())
        progression.append(record)
    csvout(out/"convergence.csv",progression)
    csvout(out/"scores.csv",case_rows)
    final, ft=dev[-1],test[-1]
    fixed=int(final.mean(axis=0).argmin())
    subsets,curve=combinations_table(final,ft)
    csvout(out/"all_subsets.csv",subsets)
    csvout(out/"size_curve.csv",curve)
    experts=[]
    for j in range(n):
        row=dict(slot=name(j), candidate=ids[-1][j], sha256=digest(groups[-1][j]))
        for label,F in [("dev",final),("test",ft)]:
            winners=tied(F,F.min(axis=1)[:,None]) & (F<PENALTY)
            win=winners[:,j]
            alone=win & (winners.sum(axis=1)==1)
            other=np.delete(F,j,axis=1).min(axis=1)
            row.update({label+"_cpi":float(F[:,j].mean()), label+"_valid":int((F[:,j]<PENALTY).sum()),
                        label+"_any_best":int(win.sum()),label+"_only_best":int(alone.sum()),
                        label+"_tie_adjusted_wins":float((win/np.maximum(winners.sum(axis=1),1)).sum()),
                        label+"_drop_delta":float(other.mean()-compute_cpi(F)),
                        label+"_lost_cases":int(((other>=PENALTY)&(F[:,j]<PENALTY)).sum())})
        experts.append(row)
    csvout(out/"members.csv",experts)
    pairs=[]
    for label, F in [("dev",final),("test",ft)]:
        D=complementarity_score(compute_rank_matrix(F))
        for a,b in combinations(range(n),2):
            pairs.append(dict(split=label,a=name(a),b=name(b), mean_rank_distance=float(D[a,b]),
                 pair_cpi=compute_cpi(F[:,[a,b]]),better_single=float(F[:,[a,b]].mean(axis=0).min())))
    csvout(out/"pairs.csv",pairs)
    sensitivity=[]
    def add_sensitivity(group, F):
        if len(F):
            sensitivity.append(dict(group=group,count=len(F),**evaluate_group(F,fixed)))
    add_sensitivity("test_seed_42",ft)
    add_sensitivity("test_excluding_shared_files",ft[clean])
    strict=ft.copy()
    for i,row in enumerate(raw["infos"]):
        for j,info in enumerate(row):
            if info.get("elapsed",0)>load_config["budget"]:
                strict[i,j]=PENALTY
    add_sensitivity("strict_budget",strict)
    for p in sorted((root/"posthoc").glob("final_seed_*.json")):
        data=load(p)
        add_sensitivity(f"test_seed_{data['seed']}",np.array(data["F"]))
    for f in sorted(set(x["file"] for x in held)):
        add_sensitivity("without_"+f,ft[[x["file"]!=f for x in held]])
    csvout(out/"sensitivity.csv",sensitivity)
    group_rows=[]
    for f in sorted(set(x["file"] for x in held)):
        sub=ft[[x["file"]==f for x in held]]
        group_rows.append(dict(group=f,count=len(sub),**evaluate_group(sub,fixed)))
    csvout(out/"by_file.csv",group_rows)
    counts=Counter()
    elapsed=[]
    evals=sorted((root/"evaluations").glob("*.json"))
    for path in evals:
        for score,detail in load(path)["rows"]:
            counts[detail["status"]]+=1
            if score < PENALTY:
                elapsed.append(detail["elapsed"])
    usage=load(root/"usage.json") if (root/"usage.json").is_file() else {"calls":[]}
    calls=usage["calls"]
    usage_totals={field:sum(c.get(field) or 0 for c in calls) for field in (
        "prompt_tokens","completion_tokens","cached_tokens","reasoning_tokens")}
    if calls:
        assert usage_totals["prompt_tokens"]==usage["prompt_tokens_total"]
        assert usage_totals["completion_tokens"]==usage["completion_tokens_total"]
    hits=usage_totals["cached_tokens"]
    cost=((usage_totals["prompt_tokens"]-hits)*.75+hits*.075+usage_totals["completion_tokens"]*4.5)/1e6
    # A high CPI for an infeasible single is not an estimate of an actual schedule cost.
    summary=dict(
        config=load_config, primary=load(root/"complete.json"),
        initial_dev=metrics(dev[0]),initial_test=metrics(test[0]),
        final_dev=metrics(final), final_test=evaluate_group(ft,fixed),
        dev_gain=change(compute_cpi(dev[0]),compute_cpi(final)),
        test_gain=change(compute_cpi(test[0]),compute_cpi(ft)),
        min_test_size=next(r for r in curve if tied(r["test_oracle_cpi"],compute_cpi(ft))),
        min_dev_size=next(r for r in curve if tied(r["dev_cpi"],compute_cpi(final))),
        unique_candidates=len(set(candidates)), distinct_chosen=len({c for g in groups for c in g}),
        operator_counts={k:sum(row[k] for row in logs) for k in ["O1","O2","O3","O4","O5","O6","O7"]},
        discarded=sum(x["discarded"] for x in logs),
        test_cases_unique_best=sum(r["test_only_best"] for r in experts),
        test_contributors=sum(r["test_only_best"]>0 for r in experts),
        test_files_shared=sorted({x["file"] for x in held}&trainfiles),
        statuses=dict(counts), eval_pairs=sum(counts.values()), ok_over_budget=sum(x>load_config["budget"] for x in elapsed),
        calls=len(calls), failed_calls=sum(x["status"]!="ok" for x in calls),
        efforts=dict(Counter(x.get("reasoning_effort") for x in calls)),
        model_versions=dict(Counter(x.get("model") for x in calls)),
        estimated_usd=cost, **usage_totals)
    save(out/"summary.json",summary)
    print("Verified",len(groups),"snapshots,",len(subsets),"subsets")
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    analyze(Path(sys.argv[1]))
