"""Offline regression checks for the research note. No model calls."""
from itertools import combinations
import json
from pathlib import Path
import re
import sys
from urllib.parse import unquote
from html.parser import HTMLParser

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import audit
import evaluation_bounds
import make_report
import reference_probe as rp
import routing_probe as rout

DEFAULT = audit.DEFAULT


def test_ordinal_split_disagrees_with_cost():
    F = np.array([[1.,1.,3.],[2.,1.,3.],[1e10,1e10,6.],[5.,5.,8.]])
    R = audit.compute_rank_matrix(F)
    L = audit.losses(F)
    for a,b in ((0,1),(1,0)):
        result = audit.pair_summary(F,R,L,a,b)
        assert result["lead_reversed"] and result["one_sided"]
        assert result["rank_ties"] == 0
        assert result["both_failed"]==1 and result["feasible_ties"]==2
        assert result["tied_gain"] == 0 and result["original_c"]>0
    order = [2,1,0]
    assert np.array_equal(audit.losses(F[:,order]),L[:,order])
    assert L[2,0]==L[2,1]==1
    assert audit.gain(np.array([1.,0.]),np.array([0.,1.])) == .5


def test_rank_reference_against_brute_force():
    # A unique winner can change solely by including dominated reference columns.
    matrix = np.array([[1,2,3,4],[1,2,3,4],[4,1,2,3]])
    assert audit.compute_rank_matrix(matrix[:,:2]).sum(0).argmin() == 0
    assert audit.compute_rank_matrix(matrix).sum(0).argmin() == 1
    rng = np.random.default_rng(63091)
    F = rng.integers(0,4,size=(9,7))
    for fn in (audit.compute_rank_matrix, rp.same_rank):
        for excluded in range(7):
            for k in (1,2,3,5):
                sets=np.array(list(combinations(range(6),k)))
                R = fn(F)
                res=rp.comparison(F,R,excluded,k,sets)
                orig=np.delete(R,excluded,axis=1)
                new=fn(np.delete(F,excluded,axis=1))
                def score(mat):
                    values=[mat[:,ix].min(axis=1).sum() for ix in sets]
                    return {i for i,v in enumerate(values) if v==min(values)}
                a,b=score(orig),score(new)
                assert (res["orig_n"],res["rerank_n"],res["common"])==(len(a),len(b),len(a&b))
                assert res["disjoint"]==int(not (a&b))


def test_zero_bound_reads_only_allowed_rows():
    old=np.array([[0,4],[3,2],[0,0]])
    new=np.array([[0,0],[1,2],[0,0]])
    called=[]
    def ask(ids):
        called.extend(ids.tolist())
        return new[ids]
    idx,need,skip=evaluation_bounds.certificate(old,ask,2)
    assert need==[0,2] and called==[1]
    assert np.array_equal(skip,[True,False,True])
    assert np.array_equal(idx,np.column_stack((old,new)).argmin(1))
    assert evaluation_bounds.certificate(np.array([[0],[2]]),lambda ids:np.array([[1]]),1) is None


def test_routing_never_uses_held_outcomes():
    rng=np.random.default_rng(3495)
    files=np.repeat(np.arange(5),3)
    X=rng.integers(0,5,(15,2))
    F=rng.integers(1,6,(15,10))
    ix,iy=np.array(list(combinations(range(10),2))).T
    mask=files!=3
    def derive(costs):
        ranks=audit.compute_rank_matrix(costs)
        L=np.rint(audit.losses(costs)*10).astype(int)
        a,b=L[:,ix],L[:,iy]
        return (rout.scores(X,files,mask,ranks,ix,iy,a,b),
                rout.choose_rules(X,mask,a,b))
    before,predict=derive(F)
    F[~mask]=rng.integers(12,93,(3,10))
    after,other=derive(F)
    for k in before:
        assert np.array_equal(before[k], after[k])
    assert np.array_equal(predict,other)


def test_only_dev_costs_needed_and_outputs_rebuild(tmp_path):
    # Deny access to any archived test matrix by using a copy of only three files.
    loc=tmp_path/"source"
    out=tmp_path/"evidence"
    base=loc/"data"
    base.mkdir(parents=True)
    for name in ("meta.json","development.json","candidate_code.json"):
        (base/name).write_bytes((DEFAULT/"data"/name).read_bytes())
    meta=audit.load(base/"meta.json")
    meta["split"].pop("test",None)
    (base/"meta.json").write_text(json.dumps(meta),encoding="utf-8")
    audit.capture(loc,out)
    rout.run(loc,out)
    evaluation_bounds.run(loc,out)
    rp.run(loc,out)
    name_list=sorted(x.name for x in (HERE/"evidence").iterdir() if x.suffix in (".csv",".json"))
    assert len(name_list)==11
    for name in name_list:
        assert (out/name).read_bytes()==(HERE/"evidence"/name).read_bytes(),name
    dest=tmp_path/"LACE_research.html"
    make_report.build(DEFAULT,out,dest)
    assert dest.read_bytes()==make_report.REPORT.read_bytes()


def test_independent_raw_counts():
    F=np.array(audit.load(DEFAULT/"data/development.json")["F"])
    meta=audit.load(DEFAULT/"data/meta.json")
    observed=make_report.read_csv(HERE/"evidence/observed_pairs.csv")
    for item in observed:
        group=meta["groups"][int(item["iteration"])-1]
        a,b,c=(int(item[q][1:])-1 for q in ("a","b","child"))
        assert a in group and b in group and c not in group
        wins=sum(x[a]<x[b] for x in F)
        ties=sum(x[a]==x[b]<1e10 for x in F)
        failed=sum(min(x[a],x[b])>=1e10 for x in F)
        extra=sum(x[c]<min(x[l] for l in group) for x in F)
        fields=["cost_wins_a","feasible_ties","both_failed","child_beats_portfolio"]
        assert [wins,ties,failed,extra]==[int(item[k]) for k in fields]


def test_embedded_report_and_links():
    class Links(HTMLParser):
        hrefs=[]
        ids=[]
        def handle_starttag(self,tag,attrs):
            obj=dict(attrs)
            if "id" in obj:
                self.ids.append(obj["id"])
            if "href" in obj:
                self.hrefs.append(obj["href"])
            if tag in {"img","script","iframe","audio","video"}:
                assert "src" not in obj
    parser=Links()
    page=make_report.REPORT.read_text(encoding="utf-8")
    parser.feed(page)
    assert len(parser.ids)==len(set(parser.ids))
    for href in parser.hrefs:
        if href.startswith("#"):
            assert href[1:] in parser.ids
        elif not href.startswith("https://"):
            assert (HERE/unquote(href)).is_file(),href
    assert not re.search(r"sk-[a-zA-Z0-9_-]{20,}|api_key[\"']?\s*[:=]",page,re.I)
    assert not re.search(r"(?i)(?<!\w)(fetch|XMLHttpRequest|WebSocket)\(",page)
