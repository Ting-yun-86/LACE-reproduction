"""Render the self-contained 10-by-6 Aircraft Landing ablation report."""
from pathlib import Path
import csv
import base64
import json
import html
import re
import sys
import math
from collections import defaultdict

TAGS={"rank_milp":"排名 MILP","favg":"平均罚分优化","greedy_rank":"排名贪心",
    "top_mean":"平均排名前 10","random":"随机选择期望","greedy_cost":"罚分贪心（补充）"}
CORE=list(TAGS)[:5]
SEEDS=[42,43,44]


def numbers(fname):
    return json.loads(fname.read_text(encoding="utf-8"))


def cells(values,highlight=False):
    parts=["<th scope=\"row\">"+html.escape(str(values[0]))+"</th>"]
    parts+=["<td>"+html.escape(str(v))+"</td>" for v in values[1:]]
    return ('<tr class="highlight">' if highlight else '<tr>')+''.join(parts)+"</tr>"


def assemble(out):
    t=out/"tables"
    def read(name):
        with (t/(name+".csv")).open(encoding="utf-8-sig",newline="") as handle:
            return list(csv.DictReader(handle))
    def image(name):
        data=(out/"figures"/(name+".png")).read_bytes()
        return "data:image/png;base64,"+base64.b64encode(data).decode("ascii")
    meta=numbers(out/"data/meta.json")
    assert meta["source"]=="aircraft_10x6_20261222_0540"
    info=numbers(t/"summary.json")
    assert info["seeds"]==SEEDS and info["reused"]=={"42":29,"43":10,"44":10}
    main=read("curves")
    table=defaultdict(dict)
    def key(row):return "/".join(row[k] for k in ("mode","seed","iteration"))
    for row in main:
        item={k:float(row[k]) for k in ["dev_cpi","test_cpi","test_avg_score","test_survival","dev_coverage","test_coverage"]}
        item.update(members=row["members"],rows=[])
        table[key(row)][row["rule"]]=item
    assert len(table)==42 and all(len(group)==6 for group in table.values())
    cases=meta["split"]["test"]
    for row in read("test_cases"):
        entries=table[key(row)][row["rule"]]["rows"]
        c=cases[len(entries)]
        assert c["file"]==row["file"] and c["case_idx"]==int(row["case_idx"])
        entries.append([float(row["best"]),row["winners"]])
    for group in table.values():
        for item in group.values():
            assert len(item["rows"])==15
            assert math.isclose(sum(q[0] for q in item["rows"])/15,item["test_cpi"],abs_tol=1e-6)
    end=[table[f"rolling/{s}/6"] for s in SEEDS]
    primary=end[0]
    assert [round(primary[tag]["test_cpi"],3) for tag in CORE]==[2837.286,2816.286,2837.286,3163.731,2740.719]
    assert all(r["rank_milp"]["members"]==r["greedy_rank"]["members"] for r in end)
    assert all(r["random"]["test_cpi"]<r["rank_milp"]["test_cpi"]<r["top_mean"]["test_cpi"] for r in end)
    images={f"{q}/{s}":(image("cpi_"+q+f"_{s}") if s!=42 else
              "ref:"+("mainChart" if q=="rolling" else "matchedChart"))
              for q in ("rolling","matched") for s in SEEDS}
    data=dict(names=TAGS,groups=dict(table),images=images,
        instances=[[c["file"].split(".")[0]+" · "+str(c["case_idx"]),c["planes"],c["runways"]] for c in cases])
    values={"JSON":json.dumps(data,ensure_ascii=False,allow_nan=False,separators=(",",":")).replace("<",r"\u003c")}
    for token,file in {"ROLL":"cpi_rolling","MATCH":"cpi_matched","SWITCH":"switch_contribution","ORDER":"ordering",
                       "SIZE":"portfolio_size","DEV":"development","SCORES":"endpoint","AGE":"batch_priority"}.items():
        values[token]=image(file)
    values["ROUNDS"]="".join(f'<option value="{t}">第 {t} 轮</option>' for t in range(7))
    values["SEEDS"]="".join(f'<option value="{s}">{s}</option>' for s in SEEDS)
    first=[]
    for tag in CORE:
        row=primary[tag]
        first.append(cells([TAGS[tag],f'{row["dev_cpi"]:,.3f}',f'{row["test_cpi"]:,.3f}',
            f'{row["test_avg_score"]:.4f}',f'{row["test_survival"]:.2%}'],tag=="rank_milp"))
    values["ENDPOINT"]="".join(first)
    means={r["rule"]:float(r["cpi"]) for r in read("six_round_mean")
           if r["mode"]=="rolling" and r["seed"]=="42"}
    values["PROCESS"]=(f"对第 1 至 6 轮的测试 CPI 取平均，排名 MILP 为 {means['rank_milp']:,.3f}，"
                      f"排名贪心为 {means['greedy_rank']:,.3f}，平均排名组为 {means['top_mean']:,.3f}。"
                      "这反映了选择过程中的差距，六轮共享候选，不能当作六次独立实验。")
    sim,=[r for r in read("random_distribution") if r["mode"]=="rolling" and
          r["seed"]=="42" and r["iteration"]=="6"]
    values["RANDOMDETAIL"]=(f"在 {int(sim['sample_n']):,} 条模拟路径中，"
        f"{float(sim['cpi_random_wins']):.2%} 的末轮测试 CPI 低于排名 MILP。"
        f"第 5 至第 95 百分位为 {float(sim['cpi_q05']):,.3f} 至 {float(sim['cpi_q95']):,.3f}。"
        "这个范围描述随机组合之间的差异，不是均值的置信区间。")
    differences=[v for v in read("differences") if v["seed"]=="42" and v["vs"]=="top_mean"]
    assert len(differences)==2
    values["IMPROVED"]="".join(cells([r["file"].split(".")[0]+" · "+r["case_idx"],
        f'{float(r["rank_milp"]):,.2f}',f'{float(r["other"]):,.2f}',f'{float(r["reduction"]):,.2f}',
        r["milp_winners"].replace(" ","、")]) for r in differences)
    values["SEEDHEADER"]=values["SEEDHEADER2"]="".join(f"<th>种子 {s}</th>" for s in SEEDS)
    values["SEEDTABLE"]="".join(cells([TAGS[tag]]+[f'{row[tag]["test_cpi"]:,.3f}' for row in end],
                                     tag=="rank_milp") for tag in CORE)
    advantage=[100*(1-r["rank_milp"]["test_cpi"]/r["top_mean"]["test_cpi"]) for r in end]
    values["STABILITY"]=(f"相较按平均排名选前 10，排名 MILP 的 CPI 下降 {min(advantage):.2f}% 至 {max(advantage):.2f}%。"
       "三次复测中，排名贪心始终与 MILP 持平。平均罚分优化在三个种子中分别优于、持平和落后于 MILP。")
    p={(r["priority"],r["vs"]):r for r in read("priority_pairs") if r["seed"]=="42"}
    assert len(p)==8 and all(int(r["n"])==256 for r in p.values())
    values["AGECHECK"]=("保留同一批次内的随机顺序，在 256 组配对中，"
        f"较早批次优先时 MILP 对平均排名组胜出 {p['older_first','top_mean']['rank_better']} 次，"
        f"较晚批次优先时胜出 {p['newer_first','top_mean']['rank_better']} 次。"
        "在这两种排序下，MILP 相对排名贪心的 CPI 改进中位数均为 0。")
    assert all(abs(float(p[a,"greedy_rank"]["median_gain"]))<1e-7 for a in ("older_first","newer_first"))
    audit=read("size_audit")+[r for r in read("selection_audit") if r["mode"]=="matched"]
    gr=[r for r in audit if r["rule"]=="greedy_rank"]
    gap=[r for r in gr if int(r["rank_sum"])>int(r["optimal_rank_sum"])]
    assert len(gr)==60 and len(gap)==5 and set(int(r["k"]) for r in gap)=={2,4,5,6}
    conditional=[v for v in read("conditional_random") if v["seed"]=="42" and v["probe"]=="A54"]
    values["CONDITIONAL"]="".join(cells(["包含 A54" if r["condition"]=="present" else "未包含 A54",
        f'{float(r["probability"]):.0%}',f'{float(r["cpi"]):,.3f}',f'{float(r["simulated_cpi"]):,.3f}']) for r in conditional)
    scenarios={(r["rule"],r["scenario"],int(r["seed"])):float(r["cpi"]) for r in read("scenario_summary") if r["mode"]=="rolling"}
    checks=[("rank_milp","official","排名 MILP · 两种口径"),("random","official","随机期望 · 官方时限"),
           ("random","strict_seconds","随机期望 · 严格 10 秒")]
    for seed in SEEDS:
        assert scenarios["rank_milp","official",seed]==scenarios["rank_milp","strict_seconds",seed]
    values["STRICT"]="".join(cells([label]+[f'{scenarios[tag,scenario,s]:,.3f}' for s in SEEDS],
                               tag=="rank_milp") for tag,scenario,label in checks)
    extra=numbers(t/"fixed_seed_repeats.json")
    values["REPEATS"]="".join(cells([label,"、".join(f"{float(cost):,.2f} × {n}" for cost,n in sorted(
                 extra[tag]["scores"].items(),key=lambda x:float(x[0]))),f'{extra[tag]["within_10s"]}/10'])
                 for tag,label in (("A52","A52 · airland8"),("A54","A54 · airland9")))
    check=numbers(t/"witness.json")
    assert (check["exact_matches"],check["recomputed"])==(25,26)
    text=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    assert set(re.findall(r"@@([A-Z0-9_]+)@@",text))==set(values)
    page=re.sub(r"@@([A-Z0-9_]+)@@",lambda m:values[m.group(1)],text)
    target=out/"Aircraft_Landing_MILP.html"
    target.write_text(page,encoding="utf-8")
    print("Built",target.name,"bytes",target.stat().st_size)


if __name__=="__main__":
    assemble(Path(sys.argv[1]))
