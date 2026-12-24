"""Independent audit of scores and selector decisions. Python 3.10 standard library only.

Run against the extracted results directory or the original ZIP. Does not
execute archived candidate programs. Avoids NumPy, mip and LACE imports.
"""
from __future__ import annotations
from collections import defaultdict
from contextlib import nullcontext
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import StringIO
from math import comb, fsum, isclose
from pathlib import Path
from zipfile import ZipFile
import argparse
import csv
import json

RUN="runs/aircraft_landing/ablation_milp_10x6_20261222"
MODES=("rolling","matched")
RULES=("rank_milp","favg","greedy_rank","greedy_cost","top_mean","random")


@lru_cache(maxsize=None)
def no_hit(nonhits: tuple[int,...], k: int) -> Fraction:
    """Probability that k sampled survivors all exceed a cost threshold.

    The last draw first selects 10 of 20 uniformly. A uniform subset of
    k of these 10 is itself uniform among k-subsets of the 20. Partition
    it into j from the new batch and k-j from the preceding survivors.
    Recursing backwards uses no forward transition matrices or floats.
    """
    if not k:
        return Fraction(1)
    if len(nonhits)==1:
        return Fraction(comb(nonhits[0],k),comb(10,k))
    terms=(comb(nonhits[-1],j)*comb(10,k-j)*no_hit(nonhits[:-1],k-j)
           for j in range(min(k,nonhits[-1])+1))
    return sum(terms,Fraction(0))/comb(20,k)


def expected(row,mode,t,pool):
    """Exact first moment from a tail sum over all possible costs in cents."""
    values=[round(cost*100) for cost in row]
    assert all(abs(value-cost*100)<1e-4 for value,cost in zip(values,row))
    levels=sorted(set(values))
    total=Fraction(levels[0])
    for a,b in zip(levels,levels[1:]):
        if mode=="matched" and t:
            p=Fraction(comb(sum(values[j]>a for j in pool),10),comb(20,10))
        else:
            nonhits=tuple(sum(v>a for v in values[i:i+10]) for i in range(0,10*(t+1),10))
            p=no_hit(nonhits,10)
        total+=(b-a)*p
    return total/100


def parse_ids(line):
    return [int(a[1:])-1 for a in line["members"].split()]


def check_membership(meta,dev,curves):
    checked=0
    for mode in MODES:
        for tag in RULES[:-1]:
            current=list(range(10))
            for t in range(1,7):
                pool=current+list(range(t*10,t*10+10)) if mode=="rolling" else meta["pools"][t-1]
                selected=parse_ids(curves[mode,"42",str(t),tag])
                assert len(set(selected))==10 and set(selected)<=set(pool)
                assert all(parse_ids(curves[mode,s,str(t),tag])==selected for s in ("43","44"))
                ff=[[r[j] for j in pool] for r in dev]
                ranks=[]
                for row in ff:
                    ordered=sorted(range(20),key=row.__getitem__)
                    ranks.append([ordered.index(j)+1 for j in range(20)])
                if tag=="top_mean":
                    ix=sorted(range(20),key=lambda j:sum(r[j] for r in ranks))[:10]
                elif tag in ("greedy_rank","greedy_cost"):
                    weights=ranks if tag=="greedy_rank" else [[round(x*100) for x in row] for row in ff]
                    ix=[]
                    for _ in range(10):
                        gain=lambda i:sum(min(row[j] for j in ix+[i]) for row in weights)
                        ix.append(min((i for i in range(20) if i not in ix),key=gain))
                else:
                    # A solution which attains all row minima certifies global
                    # optimality on these recorded pools with no MILP solver.
                    ix=[pool.index(j) for j in selected]
                    if tag=="rank_milp":
                        assert selected==meta["groups"][t]
                        assert all(min(row[j] for j in ix)==1 for row in ranks)
                    else:
                        assert all(round(min(row[j] for j in ix)*100)==round(min(row)*100) for row in ff)
                current=[pool[i] for i in sorted(ix)]
                assert current==selected,(mode,tag,t,current,selected)
                checked+=1
    return checked


def audit(read):
    def data(key):
        return json.loads(read("data/"+key+".json"))
    def table(name):
        text=read("tables/"+name+".csv").decode("utf-8-sig")
        return list(csv.DictReader(StringIO(text)))
    def key(r):
        return r["mode"],r["seed"],r["iteration"],r["rule"]

    meta=data("meta")
    programs=data("candidate_code")
    assert len(programs)==70
    assert [sha256(programs[f"A{i:02d}"].encode()).hexdigest() for i in range(1,71)]==meta["hashes"]
    allm={"dev":data("development")["F"]}
    allm.update({str(seed):data("test_"+str(seed))["F"] for seed in range(42,45)})
    exact={}
    for group,arr in allm.items():
        assert len(arr)==(34 if group=="dev" else 15) and all(len(r)==70 for r in arr)
        for mode in MODES:
            for t in range(7):
                pool=meta["pools"][t-1] if t else list(range(10))
                exact[group,mode,t]=[expected(row,mode,t,pool) for row in arr]
    curves=table("curves")
    cases=defaultdict(list)
    for line in table("test_cases"):
        cases[key(line)].append(line)
    indexed={key(r):r for r in curves}
    assert len(indexed)==len(curves)==len(cases)==252
    assert set(indexed)=={(m,s,str(t),r) for m in MODES for s in ("42","43","44")
                          for t in range(7) for r in RULES}
    count=0
    rel=[]
    for (mode,seed,step,tag),r in indexed.items():
        t=int(step)
        saved=cases[key(r)]
        assert len(saved)==15
        for group in ("dev",seed):
            if tag=="random":
                vals=exact[group,mode,t]
            else:
                ids=parse_ids(r)
                assert len(set(ids))==10 and (t!=0 or ids==list(range(10)))
                vals=[min(row[j] for j in ids) for row in allm[group]]
            label="dev_cpi" if group=="dev" else "test_cpi"
            mu=fsum(vals)/len(vals)
            original=float(r[label])
            assert isclose(mu,original,rel_tol=5e-12,abs_tol=1e-6),(key(r),mu,original)
            if group!="dev":
                for line,value,case in zip(saved,vals,meta["split"]["test"]):
                    assert line["file"]==case["file"] and int(line["case_idx"])==case["case_idx"]
                    assert isclose(float(line["best"]),value,rel_tol=5e-12,abs_tol=1e-6)
                    count+=1
            if tag=="random":
                rel.append(abs(mu-original)/max(1,abs(original)))
    assert count==3780
    n=check_membership(meta,allm["dev"],indexed)
    return dict(candidate_programs=len(programs),cpi_values=2*len(curves),case_values=count,
                deterministic_decisions=n,expected_values=len(rel),max_relative_error=max(rel),
                final_expected_cpi_42=float(sum(exact["42","rolling",6])/15))


def main(target):
    if not __debug__:
        raise RuntimeError("Assertions are required. Run without -O.")
    archive=target.suffix.lower()==".zip"
    with ZipFile(target) if archive else nullcontext() as z:
        if archive:
            side=target.with_suffix(".sha256")
            if side.exists():
                assert side.read_text().split()[0]==sha256(target.read_bytes()).hexdigest()
            assert z.testzip() is None
            lines=z.read("SHA256SUMS.txt").decode().splitlines()
            assert len(lines)==len(z.namelist())-1
            for line in lines:
                sha,name=line.split("  ",1)
                assert sha==sha256(z.read(name)).hexdigest()
            result=audit(lambda p:z.read(RUN+"/"+p))
        else:
            result=audit(lambda p:(target/p).read_bytes())
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("target",type=Path,nargs="?",default=Path(RUN))
    main(p.parse_args().target)
