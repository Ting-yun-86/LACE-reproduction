"""Fixed-seed runtime check on two influential candidate/case pairs.

Ten fresh paired replays with external seed 42. Preserve every run, including
failures. This is a timing diagnostic, never a replacement for the original test.
"""
from pathlib import Path
import sys
import os
import argparse
import math
from collections import Counter
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from reproduction.ablation_verify import (inputs,raw_path,verify_independently,load,save,
    write_rows,scale,SPEC,_cfg,CAPTURE)

COUNT=10


def run(root,launch):
    jobs=inputs(root)
    probes=[next(j for j in jobs if j["member"]==a and j["file"]==f and j["case_idx"]==0)
            for a,f in (("A52","airland8.txt"),("A54","airland9.txt"))]
    codes=load(root/"data/candidate_code.json")
    r=load(root/"data/test_42.json")
    choices=load(root/"data/choices.json")
    favg=next(x["members"] for x in choices if x["mode"]=="rolling" and x["rule"]=="favg" and x["iteration"]==6)
    scores=np.asarray(r["F"])
    observed=scores[:,favg].min(1)
    rank=load(root/"data/meta.json")["groups"][-1]
    anchor=scores[:,rank].min(1).mean()
    alt=scores[:,[i for i in favg if i!=51]].min(1)
    assert 51 in favg
    for key in ("OPENAI_API_KEY","OPENROUTER_API_KEY"):
        os.environ.pop(key,None)
    rows=[]
    original=scale.WORKER
    try:
        if launch:
            scale.WORKER=original.replace("np.random.seed(42)","np.random.seed(42)\n"+CAPTURE)
            assert CAPTURE in scale.WORKER
        for rep in range(1,COUNT+1):
            for job in probes:
                ident=job["member"]
                path=root/"repeats"/f"{ident}_{rep:02d}.json"
                code=codes[ident]
                assert scale.digest(code)==job["hash"]
                if not path.exists():
                    if not launch:
                        raise FileNotFoundError(path)
                    score,runtime=scale.run_one(code,raw_path(job),10.)
                    save(path,dict(seed=42,trial=rep,job=job,status=runtime["status"],cost=score,
                        elapsed=runtime.get("elapsed"),schedule=runtime.get("schedule")))
                record=load(path)
                assert record["job"]==job and record["trial"]==rep and record["seed"]==42
                success=record["status"]=="ok"
                score=record["cost"]
                if success:
                    schedule={int(k):v for k,v in record["schedule"].items()}
                    data=SPEC.load_data(raw_path(job))
                    actual=_cfg.eval_func(**data,schedule=schedule)
                    direct,_=verify_independently(data,schedule)
                    assert math.isclose(score,actual,abs_tol=1e-6) and math.isclose(score,direct,abs_tol=1e-6)
                hypothetical=None
                if ident=="A52":
                    update=observed.copy()
                    update[job["row"]]=min(alt[job["row"]],score)
                    hypothetical=update.mean()
                rows.append(dict(trial=rep,member=ident,file=job["file"],case_idx=0,
                    external_seed=42,status=record["status"],original=job["expected"],rerun=score,
                    elapsed=record["elapsed"],verified=int(success),
                    under_10=int(success and record["elapsed"]<=10),
                    original_matched=int(abs(score-job["expected"])<1e-6),
                    hypothetical_favg_cpi=hypothetical,original_rank_cpi=anchor))
            print("Paired runtime check",rep,flush=True)
    finally:
        scale.WORKER=original
    write_rows(root/"tables/fixed_seed_repeats.csv",rows)
    summary={}
    for tag in ["A52","A54"]:
        subset=[r for r in rows if r["member"]==tag]
        details=dict(n=len(subset),ok=sum(r["verified"] for r in subset),
            matching=sum(r["original_matched"] for r in subset),within_10s=sum(r["under_10"] for r in subset),
            scores=dict(Counter(str(round(r["rerun"],3)) for r in subset)),
            mean_elapsed=float(np.mean([r["elapsed"] for r in subset if r["elapsed"] is not None])))
        if tag=="A52":
            v=np.array([r["hypothetical_favg_cpi"] for r in subset])
            details.update(vs_rank_better=int(sum(v<anchor-1e-6)),vs_rank_equal=int(sum(abs(v-anchor)<=1e-6)),
                           vs_rank_worse=int(sum(v>anchor+1e-6)))
        summary[tag]=details
    save(root/"tables/fixed_seed_repeats.json",summary)
    print(summary)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    run(args.root,args.run)
