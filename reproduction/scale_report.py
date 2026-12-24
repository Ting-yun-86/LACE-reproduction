"""Make a standalone offline interactive companion to the dated 10 x 6 report.

This report includes run-specific interpretation. Guard against mixing data
from a different experiment into that interpretation.
"""
from pathlib import Path
import base64
import csv
import json
import math
import re
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
RUN_ID="aircraft_10x6_20261222_0540"
TAGS={"dev_1":"开发集单算法 H09","test_1":"事后单算法 H07","dev_2":"开发集 2 个",
      "dev_4":"开发集 4 个","test_4":"事后 4 个","dev_5":"开发集 5 个","full_10":"全部 10 个"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def image(folder,stem):
    return "data:image/png;base64,"+base64.b64encode((folder/(stem+".png")).read_bytes()).decode("ascii")


def tabrow(cells,em=False):
    return ('<tr class="em">' if em else "<tr>")+'<th scope="row">'+cells[0]+"</th>"+"".join(
        "<td>"+v+"</td>" for v in cells[1:])+"</tr>"


def assembled(root):
    out=root/"analysis"
    scores=read(out/"convergence.csv")
    assert len(scores)==7 and root.name==RUN_ID
    checks=[3002.131,3002.131,2747.286,2747.286,2814.702,2837.286,2837.286]
    assert np.allclose([float(x["test_cpi"]) for x in scores],checks,atol=.00051,rtol=0)
    assert abs(float(scores[-1]["dev_cpi"])-4939.098)<.001
    rows=[]
    for t,s in enumerate(scores):
        rows.append(tabrow([str(t),f'{float(s["dev_cpi"]):,.3f}',s["dev_valid"]+" / 34",
            f'{float(s["test_cpi"]):,.3f}',s["test_valid"]+" / 15",s["new_members"] if t else "初始化"],t==6))
    controls=read(out/"equal_budget.csv")
    assert len(controls)==21
    table=[]
    for tag,label in TAGS.items():
        subset=sorted((r for r in controls if r["arm"]==tag),key=lambda r:int(r["seed"]))
        assert [r["seed"] for r in subset]==["42","43","44"]
        vals=[f'{float(r["cpi"]):,.3f}' if r["covered"]=="15" else
            f'{float(r["cpi"])/1e8:.3f} 亿（{r["covered"]}/15）' for r in subset]
        table.append(tabrow([label,f'{float(subset[0]["seconds_per_member"]):g}']+vals,tag=="full_10"))
    limited=[r for r in controls if r["arm"]=="full_10"]
    assert np.allclose([float(r["cpi"]) for r in limited],2837.286)
    assert np.allclose([float(r["strict_cpi"]) for r in limited],[2837.286,2837.286,2997.216])
    note=("每个算法分到 1 秒时，三个种子的组合均覆盖 15 例，CPI 均为 <strong>2,837.286</strong>。"
          "若再按实际求解时长剔除超出 1 秒的结果，种子 42、43 的 CPI 保持不变，种子 44 升至 2,997.216。"
          "因此，对严格限时的表现仍需单独验证。")
    ids=[r["slot"] for r in read(out/"members.csv")]
    cases=load(root/"split.json")["test"]
    matrices={"42":load(root/"test_results.json")["F_test"]}
    for seed in ("43","44"):
        matrices[seed]=load(root/"posthoc"/f"final_seed_{seed}.json")["F"]
    assert all(np.asarray(m).shape==(15,10) for m in matrices.values())
    arms=load(root/"budget_control/plan.json")["members"]
    choices={key:sum(1<<i for i in arms[tag]) for key,tag in zip(["full","dev5","test4","dev1","test1"],
             ["full_10","dev_5","test_4","dev_1","test_1"])}
    data=dict(ids=ids,cases=[[c["file"].split(".")[0]+" · "+str(c["case_idx"]),c["planes"],c["runways"]] for c in cases],
              matrices=matrices,choices=choices)
    numbered=read(out/"all_subsets.csv")
    seen=set()
    for row in numbered:
        idx=[ids.index(h) for h in row["members"].split()]
        mask=sum(1<<i for i in idx)
        seen.add(mask)
        f=np.array(matrices["42"])[:,idx].min(axis=1)
        assert math.isclose(f.mean(),float(row["test_cpi"]),abs_tol=1e-6)
        assert sum(f<1e10)==int(row["test_valid"])
    assert seen==set(range(1,1024))
    checks=load(out/"verification.json")
    assert checks["witnesses"]==15 and checks["import_diagnostic_cases"]==checks["import_diagnostic_valid"]==10
    assert checks["import_diagnostic_improved"]==0 and checks["official_coverage"]==15
    verify=(f'按主测试的最低罚分重新生成 15 份时刻表，共 {checks["landings"]} 条降落记录。'
            '每份时刻表均通过原始约束检查，复算罚分与主测试逐例一致。'
            f'在相同条件下，仓库随附组合的 CPI 为 <strong>{checks["official_cpi"]:,.3f}</strong>。'
            f'本次组合低 <strong>{checks["gain_pct"]:.2f}%</strong>，'
            f'{checks["improved"]} 例更好、{checks["tied"]} 例持平、{checks["worse"]} 例更差。')
    baseline=[]
    for r in read(out/"shipped_comparison.csv"):
        a,b=float(r["official"]),float(r["evolved"])
        delta=f'{a-b:+,.2f}' if abs(a-b)>1e-6 else "0"
        baseline.append(tabrow([r["file"].split(".")[0]+" · "+r["case_idx"],
                       f'{a:,.2f}',f'{b:,.2f}',delta,r["verified_by"]]))
    page=Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    values=dict(ROUNDS="".join(rows),CONTROL="".join(table),BUDGET_NOTE=note,
                VERIFY=verify,OFFICIAL="".join(baseline),
                PAYLOAD=json.dumps(data,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c"),
                CURVE=image(out,"cpi_convergence"),HEAT=image(out,"complementarity"),
                FULL=image(out,"cpi_full"),SIZE=image(out,"subset_size"))
    for key,val in values.items():
        placeholder="@@"+key+"@@"
        assert page.count(placeholder)==1
        page=page.replace(placeholder,val)
    assert not re.search("@@[A-Z_]+@@",page)
    target=out/"Aircraft_Landing.html"
    target.write_text(page,encoding="utf-8")
    print("Verified 1023 subsets and rendered",target,target.stat().st_size,"bytes")


if __name__=="__main__":
    assembled(Path(sys.argv[1]))
