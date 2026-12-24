"""Build a self-contained reading copy from the completed local studies."""
import argparse
import csv
from html import escape
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1] / "runs/aircraft_landing/ablation_milp_10x6_20261222"
REPORT = HERE / "LACE_research.html"


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def rows(items, **select):
    return [r for r in items if all(str(r.get(k)) == str(v) for k, v in select.items())]


def one(items, **select):
    match = rows(items, **select)
    assert len(match) == 1, select
    return match[0]


def tr(*values):
    return "<tr>" + "".join(("<th scope=\"row\">" if k == 0 else "<td>") +
        escape(str(v)) + ("</th>" if k == 0 else "</td>") for k, v in enumerate(values)) + "</tr>"


def pair_data(obs):
    result, options, appendix = [], [], []
    for r in obs:
        score = lambda *keys: [int(r[x]) for x in keys]
        slot = int(r["request"])
        label = f'#{slot} · 第 {r["iteration"]} 轮 · {r["operator"]} · {r["a"]} / {r["b"]}'
        c = score("cost_wins_a","cost_wins_b","feasible_ties","both_failed")
        p = score("rank_wins_a","rank_wins_b","rank_ties")+[0]
        assert sum(c) == sum(p) == 34 and p[-2:] == [0, 0]
        if r["lead_reversed"] == "1":
            summary = "严格胜场较多的一方发生反转。"
        elif c[0] == c[1]:
            summary = "按成本比较，双方严格胜场相同。"
        else:
            summary = "按成本比较，严格胜场较多的一方保持不变。"
        summary += f'子代 {r["child"]} ' + ("经修复后，" if int(r["repaired"]) else "")
        if int(r["child_beats_portfolio"]):
            summary += f'在 {r["child_beats_portfolio"]} 个开发实例上降低了原组合的最低罚分'
        else:
            summary += '未能在任何开发实例上降低原组合的最低罚分'
        summary += "，并留在最终组合中。" if int(r["kept_final"]) else "，未进入最终组合。"
        result.append(dict(id=slot, label=label, names=[r["a"],r["b"]], groups=[p,c],
                           summary=summary, child=r["child"]))
        selected = " selected" if slot == 30 else ""
        options.append(f'<option value="{slot}"{selected}>{escape(label)}</option>')
        appendix.append(tr(f'{slot} / {r["operator"]}', f'{r["a"]} / {r["b"]}',
                          f"{p[0]} / {p[1]}", f"{c[0]} / {c[1]}", c[2], c[3], r["child"],
                          r["child_beats_portfolio"]))
    assert len(result) == len({r["id"] for r in result}) == 32
    chosen = one(result, id=30)
    def strip(i):
        return "".join(f'<span class="v{j}" style="width:{n/34*100:.8f}%"></span>'
                       for j,n in enumerate(chosen["groups"][i]))
    return dict(PAIRDATA=json.dumps(result, ensure_ascii=False).replace("<",r"\u003c"),
                OPTIONS="".join(options), APPENDIX="".join(appendix),
                BAR0=strip(0),BAR1=strip(1),EXPL=escape(chosen["summary"]),
                PAIRLABEL=escape(chosen["label"]),
                CELLS="".join(tr(lab,*g) for lab,g in zip(["提示","成本"],chosen["groups"])))


def build(study=BASE, evidence=HERE/"evidence", dest=REPORT):
    tab = study/"tables"
    table = lambda name: read_csv(tab/(name+".csv"))
    data = lambda name: read_csv(evidence/(name+".csv"))
    js = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))
    s = js(evidence/"summary.json")
    study_sum = js(tab/"summary.json")
    primary = study_sum["primary"]
    assert (study_sum["development"],study_sum["test"],study_sum["portfolio"],
            study_sum["rounds"],study_sum["n_observed_programs"]) == (34,15,10,6,70)
    compared = {x["rule"]:x for x in primary}
    assert compared["rank_milp"]["members"] == compared["greedy_rank"]["members"]
    savings = compared["top_mean"]["test_cpi"]-compared["rank_milp"]["test_cpi"]
    assert round(savings,3) == 326.445 and round(100*savings/compared["top_mean"]["test_cpi"],2)==10.32
    diff = rows(table("differences"),seed=42,vs="top_mean")
    assert [(d["file"], d["runways"], round(float(d["reduction"]),2)) for d in diff] == [
        ("airland7.txt","1",2424),("airland9.txt","1",2472.67)]
    curves = table("curves")
    match = rows(curves,mode="matched",iteration=6,seed=42)
    assert len({one(match,rule=k)["members"] for k in ["rank_milp","greedy_rank","top_mean"]}) == 1
    pos = one(table("priority_pairs"),seed=42,priority="mixed",vs="top_mean")
    assert (pos["rank_better"],pos["tied"],pos["other_better"],round(float(pos["median_gain"]),3)) == (
        "158","41","57",3.424)
    alt = rows(table("midrank"),mode="rolling",iteration=6,seed=42)
    assert [round(float(one(alt,rule=k)["test_cpi"]),3) for k in ("rank_milp","top_mean")] == [
        2857.953,2817.953]
    ties = one(table("tied_optima"),seed=42,iteration=5,objective="rank_milp")
    assert ties["number"]=="11" and [round(float(ties[k]),3) for k in ("cpi_min","cpi_max")]==[
        2506.777,2837.286]
    # The fixed 20-candidate / k=10 reference is in the main matched audit.
    sizes = table("size_audit") + rows(table("selection_audit"), mode="matched", k=10)
    rank = rows(sizes,rule="rank_milp")
    missed = [r for r in rank if int(r["dev_valid"])<34]
    assert len(rank)==60 and len(missed)==12 and max(int(r["k"]) for r in missed)==4
    assert all(int(r["dev_valid"]) == 34 for r in rows(sizes,rule="favg"))
    assert sum(int(r["rank_sum"]) < int(one(sizes,rule="greedy_rank",k=r["k"],
                  iteration=r["iteration"])["rank_sum"]) for r in rank)==5
    assert [(x["rule"],x["dev_valid"]) for x in rows(sizes,iteration=1,k=4)
            if x["rule"] in ("rank_milp","favg")] == [("rank_milp","32"),("favg","34")]
    means = rows(table("six_round_mean"),mode="rolling",seed=42)
    methods = dict(rank_milp="排名 MILP", greedy_rank="排名贪心", top_mean="平均排名前 10",
                   favg="罚分 MILP", random="随机保留的期望")
    compare = []
    for key,title in methods.items():
        x = compared[key]
        avg = float(one(means,rule=key)["cpi"])
        compare.append(tr(title,f"{avg:,.3f}",f'{x["test_cpi"]:,.3f}',
                          f'{x["test_avg_score"]:.4f}',f'{x["test_survival"]:.2%}'))

    obs = data("observed_pairs")
    pair_table = []
    for op in ("O3","O4","both"):
        part = obs if op=="both" else rows(obs,operator=op)
        z = s[op]
        assert len(part) == z["requests"]
        for key in ("feasible_ties","both_failed","exact_ties","lead_reversed","rank_ties"):
            assert sum(int(q[key]) for q in part)==z[key]
        pair_table.append(tr("合计" if op=="both" else op, z["requests"], z["comparisons"],
                             z["feasible_ties"], z["both_failed"],
                             f'{z["exact_ties"]/z["comparisons"]:.1%}',
                             f'{z["lead_reversed"]}/{z["requests"]}'))
    assert s["O3"]["exact_ties"]==276 and s["O3"]["lead_reversed"]==11
    assert s["both"]["exact_ties"]==542 and s["both"]["lead_reversed"]==17
    g = data("feature_groups")
    assert len(g)==32*12
    hard = one(g,request=30,feature="planes",value=500)
    assert [int(hard[f]) for f in ("n","wins_a","wins_b","both_failed","both_timeouts")] == [5,0,1,4,4]
    single = one(g,request=30,feature="runways",value=1)
    assert [int(single[f]) for f in ("n","wins_a","wins_b","valid_ties","both_failed")]==[9,0,7,1,1]
    new = rows(data("child_improvements"),request=16)
    assert sorted(int(x["runways"]) for x in new)==[1,2,4,5]
    assert all(x["child"]=="A15" and x["planes"]=="500" and x["newly_feasible"]=="1" for x in new)
    assert [round(f(float(x["elapsed_s"]) for x in new),2) for f in (min,max)]==[0.66,1.45]
    C1 = max(rows(data("available_pairs"),iteration=1),key=lambda r:float(r["original_c"]))
    assert [C1[k] for k in ["a","b","cost_wins_a","cost_wins_b","both_failed"]]==["A01","A05","29","0","5"]
    assert s["dev_status"]==dict(ok=1989,hard_timeout=240,timeout=35,infeasible=116)
    assert s["valid_over_10"]==362 and s["final_hard_without_soft"]==23
    assert s["O3"]["positive_stump"]==3 and s["O3"]["negative_stump"]==4
    assert s["all_pairs"]["one_sided"]==69
    splits = js(study/"data/meta.json")["split"]
    assert {x["planes"] for x in splits["train"]}=={10,15,20,150,200,250,500}
    assert {x["planes"] for x in splits["test"]}=={20,30,44,50,100}
    assert {x["file"] for x in splits["train"]} & {x["file"] for x in splits["test"]} == {"airland5.txt"}
    routing = {r["policy"]:r for r in rows(data("nested_summary"),aggregation="case")}
    labels = dict(uniform="均匀抽样",official="原始绝对名次差 C", stable_gain="原名次的切换收益",
                  equal_distance="并列同分后的绝对差",gain="同分损失的切换收益 G",cv_gain="内层留出估计的正收益")
    route_table = [tr(name,*[f'{float(routing[key][f]):.4f}' for f in ("constant","stump","oracle","change")])
                   for key,name in labels.items()]
    pools = data("pool_coverage")
    pool_table = [tr(q["iteration"],q["exact_shared"],q["rank_required"],q["rank_optima"],
                     q["cost_cover_min"],q["cost_cover_sets"]) for q in pools]
    assert [int(x["rank_optima"]) for x in pools] == [1001,1001,66,11,11,1]
    assert [int(pools[-1][k]) for k in ("exact_shared","cost_cover_min","cost_cover_sets")] == [30,5,3]
    ref = data("reference_dependence")
    for kind, totals in (("ordinal",(410,14,4)),("shared",(410,10,2))):
        z = rows(ref,scheme=kind)
        assert (len(z),len(rows(z,changed=1)),len(rows(z,disjoint=1)))==totals
        assert not rows(z,changed=1,k=10)
    flip = one(ref, iteration=6,reference_only="A57",scheme="ordinal",k=5)
    assert [flip[k] for k in ("dominated_by","orig_n","rerank_n","first_old","first_new")]==[
        "A49","1","1","A01 A08 A13 A25 A49","A01 A08 A13 A25 A33"]
    cert = data("evaluation_bounds")
    assert [sum(int(r[k]) for r in cert) for k in ("cells","initially_unneeded","min_saved",
             "max_saved","saved_if_archived","saved_if_hash","hash_matches_cbc")] == [
        2040,470,316,408,323,338,1]
    variables = dict(MAINTABLE="".join(compare), PAIRTABLE="".join(pair_table),
                     POOLTABLE="".join(pool_table), ROUTETABLE="".join(route_table), **pair_data(obs))
    template = (HERE/"template.html").read_text(encoding="utf-8")
    assert set(re.findall(r"@@([A-Z0-9]+)@@",template)) == set(variables)
    html = re.sub(r"@@([A-Z0-9]+)@@",lambda m:variables[m[1]],template)
    assert "@@" not in html
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(html,encoding="utf-8",newline="\n")
    print(f"{dest.name}  {len(obs)} requests  {len(ref)} reference checks  {len(html)} characters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", type=Path, default=BASE)
    parser.add_argument("--evidence", type=Path, default=HERE/"evidence")
    parser.add_argument("--output", type=Path, default=REPORT)
    a = parser.parse_args()
    build(a.ablation,a.evidence,a.output)
