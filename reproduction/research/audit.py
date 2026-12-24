"""Offline mechanism checks for the completed Aircraft Landing 10 x 6 search.

Default input is the ablation directory and the supplied digest-only request
index. --index-source builds that index from the *original* local search logs.
No model calls. Archived programs are formatted as text and never executed.
Only development costs enter the new diagnostics.
"""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
import os
import sys
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ["LACE_NO_TOOLS"] = "0"

import numpy as np
from lace.evolution.cpi import PENALTY
from lace.evolution.rank_matrix import compute_rank_matrix, complementarity_score
from lace.evolution.operators import o3_complementary_crossover as o3
from lace.evolution.operators import o4_comparative_synthesis as o4
from lace.evolution.operators._common import extract_python
from problems.aircraft_landing.spec import SPEC

BASE = ROOT / "runs/aircraft_landing"
DEFAULT = BASE / "ablation_milp_10x6_20261222"
INDEX = HERE / "request_index.json"
HASH = lambda text: sha256(text.encode("utf-8")).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(out, name, data):
    with (out / (name + ".csv")).open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def build_index(source, meta, codes):
    """No prompts, answers or paths in the exported request index."""
    assert source.name == meta["source"]
    hist = load(source / "history.json")
    assert len(hist) == 6
    generation = []
    for path in sorted((source / "requests").glob("*.json")):
        req = load(path)
        op = re.search(r"\((O[1-5])\)", req["task"])
        if op:
            assert not req.get("empty")
            generation.append((int(path.stem), op[1], req["digest"], req["response"]))
    assert len(generation) == 60
    result = []
    for t, entry in enumerate(hist, 1):
        subset = generation[(t-1)*10:t*10]
        assert entry["iteration"] == t and not entry["discarded"]
        assert Counter(x[1] for x in subset) == Counter(entry["op_success"]) == Counter(entry["op_usage"])
        for j, (req_id, op, digest, text) in enumerate(subset):
            child = t*10+j
            trial = load(source / "attempts" / f"{child-9:03d}.json")
            assert trial["ok"] and trial["iteration"] == t and trial["code"] == codes[child]
            s = trial["stats"]
            if not s["o6_calls"] and not s["o7_calls"]:
                assert extract_python(text) == codes[child]
            if op in ("O3", "O4"):
                result.append(dict(iteration=t, request=req_id, op=op, digest=digest,
                                   child=child, repaired=bool(s["o6_calls"] or s["o7_calls"])))
    assert Counter(x["op"] for x in result) == Counter(O3=15, O4=17)
    INDEX.write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")


class Recorder:
    """A local observer of the stock prompt-building function, with no transport."""
    def chat(self, prompt, system=None):
        self.digest = HASH(json.dumps([system, prompt]))
        self.text = prompt
        return ""


def prompt_map(H, F, R):
    """Regenerate the actual request hashes over all allowed parent draws."""
    table = {}
    for op, module in (("O3", o3), ("O4", o4)):
        draws = ([i] for i in range(45)) if op == "O3" else (
            [i, j] for i in range(10) for j in range(9))
        for draw in draws:
            rec = Recorder()
            with patch.object(np.random, "choice", side_effect=draw):
                _, info = module.generate(SPEC, H, F, R, rec)
            a, b = (int(x) for x in info["parents"])
            wa, wb = info["a_wins"], info["b_wins"]
            assert (wa, wb) == (int((R[:, a]<R[:, b]).sum()), int((R[:, b]<R[:, a]).sum()))
            assert wa+wb == len(F)
            if op == "O3":
                assert a<b and "0 ties" in rec.text
            else:
                assert f"ties / both-fail  0/{len(F)}" in rec.text
            assert table.setdefault((op, rec.digest), (a,b)) == (a,b)
    return table


def losses(cost):
    """Order-invariant competition rank, 0 for best, 1 for failure."""
    ranks = (cost[:,None,:] < cost[:,:,None]).sum(axis=2)
    return np.where(cost < PENALTY, ranks/float(cost.shape[1]), 1.0)


def gain(a, b):
    """Static best single loss minus the loss of an oracle able to switch."""
    g = min(a.mean(), b.mean()) - np.minimum(a, b).mean()
    check = (np.abs(a-b).mean() - abs((a-b).mean()))/2
    assert abs(g-check) < 1e-10
    return 0.0 if abs(g)<1e-12 else float(g)


def pair_summary(F, R, L, a, b):
    x, y = F[:,a], F[:,b]
    rank_a, rank_b = R[:,a], R[:,b]
    aw, bw = int((x<y).sum()), int((x>y).sum())
    empty = int(((x>=PENALTY)&(y>=PENALTY)).sum())
    equal = int(((x==y)&(x<PENALTY)).sum())
    assert aw+bw+equal+empty == len(x)
    awr = int((rank_a<rank_b).sum())
    bwr = int((rank_a>rank_b).sum())
    assert awr == aw+(equal+empty)*(a<b) and bwr == bw+(equal+empty)*(b<a)
    gi = gain(L[:,a], L[:,b])
    assert (gi>0) == (min(aw,bw)>0)
    return dict(rank_wins_a=awr,rank_wins_b=bwr,rank_ties=len(x)-awr-bwr,
                cost_wins_a=aw,cost_wins_b=bw,feasible_ties=equal,both_failed=empty,
                exact_ties=equal+empty,lead_reversed=int((awr-bwr)*(aw-bw)<0),
                one_sided=int(min(aw,bw)==0),original_c=float(np.abs(rank_a-rank_b).mean()),
                stable_gain=gain(rank_a,rank_b),tied_distance=float(np.abs(L[:,a]-L[:,b]).mean()),
                tied_gain=gi)


def fit_rule(X, y):
    """Minimum empirical loss over two constants and one-threshold dispatchers.
    X has plane and runway counts only. Columns of y are in canonical id order.
    """
    choices = [(float(y[:,j].sum()), -1, 0, j) for j in (0,1)]
    for col in range(X.shape[1]):
        levels = np.unique(X[:,col])
        for lo, hi in zip(levels, levels[1:]):
            threshold = (lo+hi)/2.0
            left = X[:,col] <= threshold
            for j in (0,1):
                loss = float(y[left,j].sum()+y[~left,1-j].sum())
                choices.append((loss,col,threshold,j))
    # Simple constants have priority in ties. Integers are used for fitting.
    return min(choices[:2])[3], min(choices)[1:]


def routing(X, groups, L, ids):
    """Leave one raw file out on development only. This is a descriptive probe."""
    yy = np.rint(L[:,ids]*10).astype(np.int64)
    assert np.allclose(yy/10, L[:,ids])
    routed = np.zeros(len(L))
    baseline = np.zeros(len(L))
    for file in np.unique(groups):
        mask = groups==file
        const, (col,cut,j) = fit_rule(X[~mask], yy[~mask])
        route = np.full(mask.sum(),j) if col == -1 else np.where(X[mask,col]<=cut,j,1-j)
        routed[mask] = yy[mask][np.arange(mask.sum()),route]/10
        baseline[mask] = yy[mask, const]/10
    oracle = yy.min(axis=1)/10
    assert (routed>=oracle).all() and (baseline>=oracle).all()
    return dict(fold_constant=float(baseline.mean()),fold_stump=float(routed.mean()),
                fold_oracle=float(oracle.mean()),fold_delta=float((baseline-routed).mean()))


def min_cover(F):
    """Smallest subset of members preserving the best observed cost on each row."""
    best = F.min(axis=1)
    assert np.all(best<PENALTY)
    masks = [sum(1<<int(row) for row in np.flatnonzero(col==best)) for col in F.T]
    full = (1<<len(F))-1
    for k in range(1,11):
        hits = 0
        for subset in combinations(range(F.shape[1]),k):
            cover = 0
            for j in subset:
                cover |= masks[j]
            if cover==full:
                hits+=1
        if hits:
            return k,hits
    raise AssertionError("no cover found")


def pool_summary(t, F):
    first = np.unique(F.argmin(axis=1))
    ties = (F==F.min(1)[:,None]).sum(axis=1)
    size, hits = min_cover(F)
    assert len(first)<=10 and (ties>=1).all()
    from math import comb
    return dict(iteration=t,exact_shared=int((ties>1).sum()),all_equal=int((ties==20).sum()),
                unique_win_rows=int((ties==1).sum()),rank_required=len(first),
                rank_optima=comb(20-len(first),10-len(first)),cost_cover_min=size,
                cost_cover_sets=hits,source_rows=len(F))



def feature_groups(actual, D, train, raw):
    """Observed comparison split by two cheap features separately. No test costs."""
    info = []
    for pair in actual:
        a, b = (int(pair[k][1:])-1 for k in ("a", "b"))
        for key in ("planes", "runways"):
            for level in sorted(set(q[key] for q in train)):
                ids = [j for j,q in enumerate(train) if q[key]==level]
                x, y = D[ids, a], D[ids, b]
                status = np.asarray(raw["status"])[ids][:, [a,b]]
                both = (x>=PENALTY) & (y>=PENALTY)
                counts = dict(wins_a=int((x<y).sum()),wins_b=int((y<x).sum()),
                              valid_ties=int(((x==y)&(x<PENALTY)).sum()),
                              both_failed=int(both.sum()))
                assert sum(counts.values()) == len(ids)
                info.append(dict(iteration=pair["iteration"],request=pair["request"],op=pair["operator"],
                                 a=pair["a"],b=pair["b"],feature=key,value=level,n=len(ids),**counts,
                                 failures_a=int((x>=PENALTY).sum()),failures_b=int((y>=PENALTY).sum()),
                                 both_timeouts=int(np.isin(status[both],["timeout","hard_timeout"]).all(1).sum())))
    return info


def capture(path, out, index_source=None):
    d = path / "data"
    m = load(d/"meta.json")
    programs = load(d/"candidate_code.json")
    codes = [programs[f"A{i:02d}"] for i in range(1,71)]
    assert [HASH(c) for c in codes] == m["hashes"]
    raw = load(d/"development.json")
    D = np.asarray(raw["F"])
    assert D.shape==(34,70)
    if index_source is not None:
        build_index(index_source, m, codes)
    index = load(INDEX)
    assert len({r["request"] for r in index}) == len(index) == 32
    train = m["split"]["train"]
    X = np.array([[c["planes"],c["runways"]] for c in train])
    file = np.array([c["file"] for c in train])
    assert len(np.unique(file))==9
    out.mkdir(parents=True, exist_ok=True)
    name = lambda j: f"A{int(j)+1:02d}"
    pairs, actual, pools, policies, improvements = [], [], [], [], []
    for t in range(1,7):
        group = m["groups"][t-1]
        pool = m["pools"][t-1]
        assert pool == group+list(range(10*t,10*t+10))
        pools.append(pool_summary(t,D[:,pool]))
        F = D[:,group]
        R = compute_rank_matrix(F)
        L = losses(F)
        C = complementarity_score(R)
        lookup = prompt_map([codes[i] for i in group], F, R)
        batch = []
        for a,b in combinations(range(10),2):
            item = dict(iteration=t,a=name(group[a]),b=name(group[b]),**pair_summary(F,R,L,a,b))
            assert abs(C[a,b]-item["original_c"])<1e-12
            fixed = sorted((a,b),key=lambda i:m["hashes"][group[i]])
            item.update(routing(X,file,L,fixed))
            batch.append(item)
        pairs.extend(batch)
        for key in ("uniform","original_c","stable_gain","tied_distance","tied_gain"):
            w = np.ones(45) if key=="uniform" else np.array([p[key] for p in batch])
            assert w.sum()>0
            w = w/w.sum()
            keys = ("one_sided","lead_reversed","exact_ties","tied_gain","fold_delta")
            policies.append(dict(iteration=t,weight=key,**{
                field: float(w @ np.array([p[field] for p in batch])) for field in keys}))
        for job in (x for x in index if x["iteration"]==t):
            a,b = lookup[job["op"],job["digest"]]
            child = job["child"]
            assert child//10==t
            best = F[:,[a,b]].min(axis=1)
            row = dict(iteration=t,request=job["request"],operator=job["op"],
                       a=name(group[a]),b=name(group[b]),child=name(child),repaired=int(job["repaired"]),
                       kept_at_birth=int(child in m["groups"][t]),kept_final=int(child in m["groups"][-1]),
                       **pair_summary(F,R,L,a,b))
            row.update(routing(X,file,L,sorted((a,b),key=lambda i:m["hashes"][group[i]])))
            row.update(child_beats_both=int((D[:,child]<best).sum()),
                       child_beats_portfolio=int((D[:,child]<F.min(axis=1)).sum()))
            for j in np.flatnonzero(D[:,child] < F.min(1)):
                improvements.append(dict(iteration=t,request=job["request"],op=job["op"],
                    child=name(child),repaired=int(job["repaired"]),
                    file=train[j]["file"],case_idx=train[j]["case_idx"],planes=train[j]["planes"],
                    runways=train[j]["runways"],previous_cost=float(F[j].min()),
                    new_cost=float(D[j,child]),elapsed_s=raw["time"][j][child],
                    newly_feasible=int(F[j].min()>=PENALTY)))
            actual.append(row)
    assert len(pairs)==270 and len(actual)==32
    # Check the exact raw ties against the cent-level sensitivity used in the original analysis.
    assert all(np.array_equal(np.rint(D[:,m["pools"][t]]*100).argmin(1), D[:,m["pools"][t]].argmin(1))
               for t in range(6))
    summary = {}
    for key in ("O3","O4","both"):
        rows = [e for e in actual if e["operator"]==key or key=="both"]
        counts = ("rank_wins_a","rank_wins_b","rank_ties","cost_wins_a","cost_wins_b",
                  "feasible_ties","both_failed","exact_ties","lead_reversed","one_sided",
                  "kept_at_birth","kept_final","repaired")
        summary[key] = dict(requests=len(rows),comparisons=len(rows)*len(D),
            **{f:sum(x[f] for x in rows) for f in counts},
            child_lowers_at_least_one=sum(x["child_beats_portfolio"]>0 for x in rows),
            positive_stump=sum(x["fold_delta"]>1e-10 for x in rows),
            negative_stump=sum(x["fold_delta"]< -1e-10 for x in rows),
            fold_mean={k:float(np.mean([x[k] for x in rows])) for k in ("fold_constant","fold_stump","fold_oracle","fold_delta")})
    summary["policies"] = {k:{field:float(np.mean([p[field] for p in policies if p["weight"]==k]))
                              for field in list(policies[0])[2:]} for k in dict.fromkeys(p["weight"] for p in policies)}
    summary["all_pairs"] = dict(n=len(pairs),one_sided=sum(x["one_sided"] for x in pairs),
        oracle_positive=sum(x["tied_gain"]>0 for x in pairs),
        positive_stump=sum(x["fold_delta"]>1e-10 for x in pairs),
        negative_stump=sum(x["fold_delta"]< -1e-10 for x in pairs))
    summary["dev_status"] = dict(Counter(np.array(raw["status"]).ravel().tolist()))
    status = np.asarray(raw["status"])
    elapsed = np.array(raw["time"], dtype=float)
    summary["valid_over_10"] = int(((status=="ok")&(elapsed>10)).sum())
    summary["final_hard_without_soft"] = int((((status=="hard_timeout").sum(0)>0)&((status=="timeout").sum(0)==0))[10:].sum())
    summary["n_unique_groups"] = int(len(np.unique(file)))
    summary["pools"] = pools
    write_csv(out,"observed_pairs",actual)
    write_csv(out,"feature_groups",feature_groups(actual,D,train,raw))
    write_csv(out,"child_improvements",improvements)
    write_csv(out,"available_pairs",pairs)
    write_csv(out,"pool_coverage",pools)
    write_csv(out,"sampling",policies)
    (out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")
    print(json.dumps(summary,indent=1))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ablation",type=Path,default=DEFAULT)
    ap.add_argument("--out",type=Path,default=HERE/"evidence")
    ap.add_argument("--index-source",type=Path,help="Optional full original 10x6 logs to recreate the digest-only index")
    args=ap.parse_args()
    capture(args.ablation,args.out,args.index_source)
