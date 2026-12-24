"""Test the dependence of rank selection on *unselectable* dominated alternatives.

In every comparison one dominated column is excluded from BOTH feasible sets.
Only its use as a reference for ranking differs. No test or generated code runs.
"""
from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from math import comb
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from audit import DEFAULT, HERE, load, compute_rank_matrix, write_csv


def same_rank(F):
    # Standard competition ranks, including shared last place for failures.
    return 1 + (F[:, None, :] < F[:, :, None]).sum(axis=2)


def comparison(F, full_R, deleted, k, subsets):
    """Exact optimum set comparison, no reliance on solver tie breaks."""
    n = F.shape[1]
    keep = np.arange(n) != deleted
    compressed = full_R[:, keep] - (full_R[:, keep] > full_R[:, [deleted]])
    remaining = F[:, keep]
    # A common representation for ordinal and competition ranks, checked below.
    assert np.array_equal(compressed, compute_rank_matrix(remaining)) or np.array_equal(
        compressed, same_rank(remaining))
    full = full_R[:, keep].astype(np.int16)
    old = np.full((len(subsets), len(full)), n + 1, dtype=np.int16)
    # The monotone rank compression commutes with the minimum.
    for col in subsets.T:
        np.minimum(old, full.T[col], out=old)
    new = old - (old > full_R[:, deleted])
    old_scores = old.sum(1)
    new_scores = new.sum(1)
    first = old_scores == old_scores.min()
    second = new_scores == new_scores.min()
    overlap = first & second
    # In the absence of any common minimizer, report minimal regret in both directions.
    def witness(mask):
        return np.flatnonzero(keep)[subsets[int(mask.argmax())]].tolist()
    return dict(k=k, feasible_sets=len(first), orig_sum=int(old_scores.min()),
                rerank_sum=int(new_scores.min()), orig_n=int(first.sum()), rerank_n=int(second.sum()),
                common=int(overlap.sum()), disjoint=int(not overlap.any()),
                changed=int(np.any(first != second)),
                min_regret_full=int(old_scores[second].min()-old_scores.min()),
                min_regret_rerank=int(new_scores[first].min()-new_scores.min()),
                first_old=witness(first), first_new=witness(second))


def run(path, out):
    meta = load(path/"data/meta.json")
    D = np.array(load(path/"data/development.json")["F"])
    assert D.shape == (34, 70)
    data = []
    enum = {k: np.array(list(combinations(range(19), k)), dtype=np.int16)
            for k in range(1, 11)}
    for t, pool in enumerate(meta["pools"], 1):
        F = D[:, pool]
        R = compute_rank_matrix(F)
        rank_wins = np.all(R[:, :, None] < R[:, None, :], axis=0)
        any_better = np.any(F[:, :, None] < F[:, None, :], axis=0)
        eligible = rank_wins & any_better
        name = lambda j: f"A{pool[j]+1:02d}"
        def names(v):
            return " ".join(name(j) for j in v)
        for j in np.flatnonzero(eligible.any(0)):
            d = int(np.flatnonzero(eligible[:, j])[0])
            assert np.all(F[:, d] <= F[:, j]) and np.any(F[:, d] < F[:, j])
            for scheme, mat in (("ordinal", R), ("shared", same_rank(F))):
                for k, sets in enum.items():
                    # If all first places can be covered, the entire family
                    # of optimal sets coincides. Avoid the large enumeration
                    # for ordinal k in this exact special case.
                    forced = sorted(set(int(u) for u in F.argmin(1)))
                    if scheme == "ordinal" and k >= len(forced):
                        assert j not in forced
                        count = comb(19-len(forced), k-len(forced))
                        witness = sorted(forced + sorted(set(range(20))-{j}-set(forced))[:k-len(forced)])
                        res = dict(k=k, feasible_sets=comb(19,k),orig_sum=len(F),rerank_sum=len(F),
                                   orig_n=count,rerank_n=count,common=count,disjoint=0,changed=0,
                                   min_regret_full=0,min_regret_rerank=0,
                                   first_old=witness, first_new=witness)
                    else:
                        res = comparison(F, mat, j, k, sets)
                    assert bool(res["disjoint"]) == bool(res["min_regret_full"]) == bool(res["min_regret_rerank"])
                    for key in ["first_old", "first_new"]:
                        res[key] = names(res[key])
                    data.append(dict(iteration=t, reference_only=name(j), dominated_by=name(d),
                                     strict_cost_rows=int((F[:,d] < F[:,j]).sum()),scheme=scheme,**res))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out, "reference_dependence", data)
    for scheme in ("ordinal", "shared"):
        z = [r for r in data if r["scheme"] == scheme]
        print(scheme, len(z), "changed", sum(r["changed"] for r in z),
              "disjoint by k", dict(Counter(r["k"] for r in z if r["disjoint"])))
        for x in [r for r in z if r["disjoint"]][:2]:
            print(x)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", type=Path, default=DEFAULT)
    parser.add_argument("--out", type=Path, default=HERE/"evidence")
    args = parser.parse_args()
    run(args.ablation, args.out)
