"""Build the standalone Aircraft Landing ablation package and optionally audit it.

The independent rebuild starts without derived tables, selection histories,
or plot files. It does not evaluate any model-generated program, use a
credential, send a model request, or write into the archived result set.
"""
from __future__ import annotations
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path, PurePosixPath
import json
import os
import posixpath
import re
import subprocess
import sys
import tempfile
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
RUN=Path("runs/aircraft_landing/ablation_milp_10x6_20261222")
NAME="Aircraft_Landing_MILP"
INPUTS=("meta","candidate_code","development","test_42","test_43","test_44")
REBUILD=(
    ("select","--sizes"),
    ("order",),
    ("priority","--select"),
    ("switch","--select"),
    ("stats",),
    ("diagnostics",),
    ("verify",),
    ("repeat",),
    ("plots",),
    ("report",)
)
REPRO=("ABLATION.md requirements-scale-win-py310.txt scale_aircraft.py scale_verify.py "
       "scale_metrics.py scale_posthoc.py "
       "level3_demo.py openai_client.py ablation_collect.py ablation_package.py ablation_audit.py "
       "test_ablation.py test_ablation_report.cjs ablation_report.html").split()
SECRET=re.compile(rb'(?:sk-(?:proj-|svcacct-|or-v1-)?[A-Za-z0-9_-]{24,}|Bearer\s+[A-Za-z0-9._-]{24,})')
SUBDIRS={
    "data":r"[a-z0-9_]+\.json",
    "figures":r"[a-z0-9_]+\.(?:png|svg)",
    "extra":r"(?:42|43|44)/A[0-9]{2}\.json",
    "tables":r"[a-z0-9_]+\.(?:csv|json)",
    "witness":r"[0-9]{2}\.json",
    "repeats":r"A(?:52|54)_[0-9]{2}\.json"
}


def digest(data):
    return sha256(data).hexdigest()


def resources():
    for name in ("LICENSE","CITATION.cff","instances.json","lace/__init__.py","lace/framework.py",
                 "scripts/run_lace.py","problems/__init__.py"):
        yield ROOT/name
    for name in ("lace/evolution","lace/contract","problems/aircraft_landing"):
        for f in sorted((ROOT/name).rglob("*.py")):
            if "__pycache__" not in f.parts and not any(p.startswith(".") for p in f.relative_to(ROOT).parts):
                yield f
    for j in range(1,14):
        yield ROOT/"problems/aircraft_landing/instances"/f"airland{j}.txt"
    for name in REPRO+[f"ablation_{job[0]}.py" for job in REBUILD]:
        yield ROOT/"reproduction"/name
    for name,pat in SUBDIRS.items():
        base=ROOT/RUN/name
        for f in sorted(base.rglob("*")):
            if f.is_file() and re.fullmatch(pat,f.relative_to(base).as_posix()):
                yield f
    for ext in ("html","pdf"):
        yield ROOT/RUN/f"{NAME}.{ext}"


def check_inputs(contents):
    def get(name):
        return json.loads(contents[(RUN/"data"/(name+".json")).as_posix()])
    meta=get("meta")
    programs=get("candidate_code")
    assert [digest(programs[f"A{i+1:02d}"].encode("utf-8")) for i in range(70)]==meta["hashes"]
    assert len(set(meta["hashes"]))==len(programs)==70
    manifest=contents["instances.json"].decode("utf-8").replace("\r\n","\n")
    assert digest(manifest.encode("utf-8"))==meta["config"]["manifest_hash"]
    cases=meta["split"]["train"]+meta["split"]["test"]
    assert len({(r["file"],r["case_idx"]) for r in cases})==len(cases)==49
    assert all("problems/aircraft_landing/instances/"+r["file"] in contents for r in cases)
    for name in INPUTS[2:]:
        observed=get(name)
        n=34 if name=="development" else 15
        for tag in ("F","time","wall","status"):
            assert len(observed[tag])==n and all(len(r)==70 for r in observed[tag])
        if name=="development":
            continue
        assert observed["seed"]==int(name[-2:])
        assert len(observed["origin"])==70
        for j,origin in enumerate(observed["origin"]):
            if origin!="new_test":
                continue
            file=(RUN/"extra"/name[-2:]/f"A{j+1:02d}.json").as_posix()
            extra=json.loads(contents[file])["rows"]
            assert len(extra)==n
            for i,(cost,stat) in enumerate(extra):
                assert cost==observed["F"][i][j]
                assert stat["status"]==observed["status"][i][j]
    counts=Counter(p.split("/")[3] for p in contents if p.startswith(RUN.as_posix()+"/"))
    assert (counts["extra"],counts["witness"],counts["repeats"])==(161,26,20)
    print("Checked the manifest, 70 programs, 49 cases, 161 new batches and 46 schedule records.",flush=True)


def check_links(contents):
    count=0
    for doc in ("README.md","reproduction/ABLATION.md"):
        links=re.findall(r"!?\[[^\]]*\]\(([^)]+)\)",contents[doc].decode("utf-8"))
        for link in links:
            if link.startswith(("https://","http://","#")):
                continue
            p=posixpath.normpath(posixpath.join(posixpath.dirname(doc),link.split("#")[0]))
            if p not in contents:
                raise ValueError(f"Missing link from {doc} to {p}")
            count+=1
    return count


def package():
    contents={}
    for f in resources():
        if f.is_symlink() or f.resolve(strict=True)!=f or not f.is_relative_to(ROOT):
            raise ValueError(f"Unsafe input {f.name}")
        key=f.relative_to(ROOT).as_posix()
        if key in contents or any(part.startswith(".") for part in PurePosixPath(key).parts):
            raise ValueError(f"Unexpected input {key}")
        data=f.read_bytes()
        if SECRET.search(data):
            raise ValueError(f"Possible credential in {key}")
        contents[key]=data
    check_inputs(contents)
    loc=RUN.as_posix()
    intro=f"""# Aircraft Landing · LACE 的 MILP 互补性选择消融

将压缩包解压后，直接打开 [交互报告]({loc}/{NAME}.html) 或 [打印版]({loc}/{NAME}.pdf)。两版均可离线阅读。

- [复现步骤、证据索引与结论边界](reproduction/ABLATION.md)
- [仅依赖 Python 标准库的分数复核程序](reproduction/ablation_audit.py)
- [逐轮选择对照]({loc}/figures/cpi_rolling.png) 与 [相同候选池的对照]({loc}/figures/cpi_matched.png)
- [逐轮数据]({loc}/tables/curves.csv) 与 [逐例数据]({loc}/tables/test_cases.csv)
- [实验配置和切分]({loc}/data/meta.json) 与 [Python 版本清单](reproduction/requirements-scale-win-py310.txt)
- [原始仓库](https://github.com/PJ-NTU/LACE/tree/d772b74690075f641be8077e69748ec482e9febf) 与 [许可](LICENSE)

包内保存本次回放用到的官方源码子集、Aircraft Landing 数据、程序文本、求解记录、分析脚本和图表。逐文件校验值见 SHA256SUMS.txt。无需密钥即可复算全部对照。随包未附虚拟环境、访问凭据或在线生成日志。
"""
    contents["README.md"]=intro.encode("utf-8")
    links=check_links(contents)
    contents["SHA256SUMS.txt"]="".join(f"{digest(v)}  {p}\n" for p,v in sorted(contents.items())).encode()
    target=ROOT/RUN/(NAME+"_results.zip")
    tmp=target.with_suffix(".zip.tmp")
    with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=7) as arc:
        for name,data in sorted(contents.items()):
            info=ZipInfo(name,date_time=(2026,12,22,0,0,0))
            arc.writestr(info,data,compress_type=ZIP_DEFLATED,compresslevel=7)
    with ZipFile(tmp) as arc:
        assert arc.testzip() is None
        assert sorted(arc.namelist())==sorted(contents)
        assert all(arc.read(k)==v for k,v in contents.items())
    tmp.replace(target)
    h=digest(target.read_bytes())
    target.with_suffix(".sha256").write_text(f"{h}  {target.name}\n",encoding="ascii")
    print("Verified",len(contents),"files,",links,"local links and",target.stat().st_size,"bytes. SHA256",h,flush=True)
    return target,h


def derived(name):
    if not name.startswith(RUN.as_posix()+"/"):
        return False
    sub=PurePosixPath(name).relative_to(RUN.as_posix())
    if sub.parts[0]=="data":
        return sub.stem not in INPUTS
    return sub.parts[0] in ("tables","figures") or sub.name==NAME+".html"


def rebuild(target,h):
    staging=ROOT/".local-tools"
    staging.mkdir(exist_ok=True)
    if staging.resolve()!=staging or digest(target.read_bytes())!=h:
        raise ValueError("Unexpected workspace or changed archive")
    env={k:v for k,v in os.environ.items() if not any(tok in k.upper() for tok in (
        "KEY","PASSWORD","CREDENTIAL","TOKEN","SECRET","PYTHONPATH","PYTHONHOME","MPLCONFIGDIR"))}
    env.update(PYTHONUTF8="1",PYTHONHASHSEED="42",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1",LACE_NO_TOOLS="0")
    with tempfile.TemporaryDirectory(prefix="abl_",dir=staging) as tmp,ZipFile(target) as arc:
        work=Path(tmp).resolve()
        assert work.parent==staging
        expected={}
        for line in arc.read("SHA256SUMS.txt").decode("utf-8").splitlines():
            sha,name=line.split("  ",1)
            data=arc.read(name)
            if digest(data)!=sha or not (work/name).resolve().is_relative_to(work):
                raise ValueError(f"Unsafe or changed {name}")
            if derived(name):
                expected[name]=sha
            else:
                arc.extract(name,work)
        assert not (work/RUN/"tables").exists()
        assert not (work/RUN/"data/choices.json").exists()
        print("Starting from input files only. Withheld",len(expected),"derived files.",flush=True)
        def execute(args):
            proc=subprocess.run([sys.executable,"-s","-u",*args],cwd=work,env=env,timeout=1200,
                                capture_output=True,text=True,encoding="utf-8")
            if proc.returncode:
                raise RuntimeError(f"{args} failed\n{proc.stdout[-1500:]}\n{proc.stderr[-1800:]}")
            return proc.stdout
        print(execute(["-m","pytest","-q","reproduction/test_ablation.py"]).strip(),flush=True)
        for name,*flags in REBUILD:
            execute([f"reproduction/ablation_{name}.py",RUN.as_posix(),*flags])
            print("Rebuilt",name,flush=True)
        different=[]
        for name,sha in expected.items():
            f=work/name
            if not f.is_file() or digest(f.read_bytes())!=sha:
                different.append(name)
        if different:
            raise AssertionError("Rebuild differs: "+", ".join(different))
        print("Byte-identical rebuild:",dict(Counter(Path(q).suffix for q in expected)),flush=True)
        print(execute(["-I","reproduction/ablation_audit.py",RUN.as_posix()]).strip(),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true",help="Also rebuild from raw inputs in a temporary directory")
    a=parser.parse_args()
    result,checksum=package()
    if a.check:
        rebuild(result,checksum)
