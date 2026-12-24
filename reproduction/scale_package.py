"""Assemble a credential-free Aircraft Landing evidence package. No model calls."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path, PurePosixPath
import os
import posixpath
import re
import subprocess
import sys
import tempfile
import zipfile
import json

ROOT=Path(__file__).resolve().parents[1]
NAME="Aircraft_Landing_10x6_results"
SECRET=re.compile(rb'(?:sk-(?:proj-|svcacct-|or-v1-)?[A-Za-z0-9_-]{24,}|Bearer\s+[A-Za-z0-9._-]{24,})')
ALLOWED={
    "analysis":{"csv","svg","png","json","html","md","py"},
    "attempts":{"json"},"evaluations":{"json"},"iters":{"json","npy"},
    "pools":{"json"},"posthoc":{"json"},"smoke":{"json"},"verification":{"json"},
    "budget_control":{"json"}
}
ROOT_FILES="start complete config split history initial_results initial_portfolio final_portfolio test_results usage"
REPRO=("SCALE.md scale_aircraft.py scale_posthoc.py scale_trace.py scale_metrics.py scale_figures.py "
       "scale_budget.py scale_verify.py scale_report.py scale_report.html scale_package.py "
       "test_scale_report.cjs level3_demo.py openai_client.py requirements-scale-win-py310.txt")
ANALYSES=("scale_trace","scale_metrics","scale_budget","scale_verify","scale_figures","scale_report")


def hashes(b):
    return hashlib.sha256(b).hexdigest()


def files(root):
    for item in ("LICENSE","CITATION.cff","REPRODUCE.md","instances.json","lace/__init__.py",
                 "lace/framework.py","scripts/run_lace.py","problems/__init__.py"):
        yield ROOT/item
    for category in ("lace/evolution","problems/aircraft_landing"):
        for entry in sorted((ROOT/category).rglob("*")):
            if "__pycache__" in entry.parts or not entry.is_file():
                continue
            if entry.suffix==".py" or (entry.parent.name=="instances" and re.fullmatch(r"airland\d+\.txt",entry.name)):
                yield entry
    for item in REPRO.split():
        yield ROOT/"reproduction"/item
    for item in ROOT_FILES.split():
        yield root/(item+".json")
    for name,extensions in ALLOWED.items():
        for f in sorted((root/name).rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            if f.suffix[1:].lower() in extensions:
                if f.suffix==".py" and not re.fullmatch(r"H\d\d\.py",f.name):
                    raise ValueError(f"Unexpected exported code {f.name}")
                yield f


def verify_links(files,doc):
    links=re.findall(r"!?\[[^\]]*\]\(([^)]+)\)",files[doc].decode("utf-8"))
    for link in links:
        if link.startswith(("http://","https://","#")):
            continue
        path=posixpath.normpath(posixpath.join(posixpath.dirname(doc),link.split("#")[0]))
        if path not in files:
            raise ValueError(f"Missing local link {doc} -> {path}")
    return len(links)


def package(root):
    root=root.resolve(strict=True)
    if root.parent != ROOT/"runs"/"aircraft_landing" or root.name!="aircraft_10x6_20261222_0540":
        raise ValueError("This report is specific to the recorded 10x6 experiment")
    loc=root.relative_to(ROOT).as_posix()
    content={}
    for path in files(root):
        if path.is_symlink() or not path.resolve(strict=True).is_relative_to(ROOT):
            raise ValueError("Unexpected source")
        key=path.relative_to(ROOT).as_posix()
        if any(p.startswith(".") for p in PurePosixPath(key).parts) or key in content:
            raise ValueError("Unexpected file")
        data=path.read_bytes()
        if key=="reproduction/SCALE.md":
            data=data.replace(b"[3 \xc3\x97 1 \xe5\xb0\x8f\xe6\xa0\xb7\xe4\xbe\x8b](LEVEL3.md)", "3 × 1 小样例".encode())
        if SECRET.search(data):
            raise ValueError(f"Possible credential in {key}")
        content[key]=data
    report=loc+"/analysis/"
    intro=f"""# LACE · Aircraft Landing · 10 × 6

解压后双击根目录的 [Aircraft_Landing.html](Aircraft_Landing.html) 即可离线交互。使用浏览器打开，不需要服务器或 API Key。

- [实验报告与数据索引]({report}REPORT.md)
- [CPI 曲线]({report}cpi_convergence.png) 和 [互补性热图]({report}complementarity.png)
- [逐例结果]({report}scores.csv) 和 [逐架飞机时刻表]({report}landings.csv)
- [复现说明](reproduction/SCALE.md) 和 [Python 环境版本](reproduction/requirements-scale-win-py310.txt)
- [原始仓库](https://github.com/PJ-NTU/LACE/tree/d772b74690075f641be8077e69748ec482e9febf) 和 [许可](LICENSE)

本包保留本次离线复核所需的官方源码子集、完整清单、Aircraft Landing 输入文件、初始与末轮程序、各轮候选池、评分与补充实验。原始记录中的绝对路径用于核对历史身份。离线复核使用相对路径定位随包的输入文件。仅在完整的官方仓库中执行新的在线进化。包内未附环境凭据、模型原始请求或虚拟环境。

文件校验值见 SHA256SUMS.txt。复核主结果无需执行候选代码。实验记录中的日期与时间以 UTC 为准。
"""
    content["README.md"]=intro.encode()
    content["Aircraft_Landing.html"]=content[report+"Aircraft_Landing.html"]
    count=sum(verify_links(content,p) for p in ("README.md","reproduction/SCALE.md",report+"REPORT.md"))
    content["SHA256SUMS.txt"]="".join(f"{hashes(v)}  {p}\n" for p,v in sorted(content.items())).encode()
    target=root/(NAME+".zip")
    temp=target.with_suffix(".zip.tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED,compresslevel=7) as z:
        for key,data in sorted(content.items()):
            info=zipfile.ZipInfo(key,date_time=(2026,12,22,0,0,0))
            z.writestr(info,data,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    with zipfile.ZipFile(temp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist())==set(content)
        assert all(archive.read(name)==data for name,data in content.items())
    os.replace(temp,target)
    checksum=hashes(target.read_bytes())
    target.with_suffix(".sha256").write_text(checksum+"  "+target.name+"\n",encoding="ascii")
    print("Verified",len(content),"files,",count,"links,",target.stat().st_size,"bytes, SHA256",checksum,flush=True)
    return target,loc


def test_rebuild(target,loc):
    check_dir=ROOT/".local-tools"
    check_dir.mkdir(exist_ok=True)
    if not check_dir.resolve().is_relative_to(ROOT):
        raise RuntimeError("Workspace-local staging required")
    env={k:v for k,v in os.environ.items() if not any(t in k.upper() for t in (
        "KEY","PASSWORD","CREDENTIAL","TOKEN","SECRET","PYTHONPATH"))}
    env.update(PYTHONUTF8="1",PYTHONHASHSEED="42",OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1")
    with tempfile.TemporaryDirectory(prefix="audit_",dir=check_dir) as temporary:
        workspace=Path(temporary).resolve()
        assert workspace.parent==check_dir.resolve()
        with zipfile.ZipFile(target) as archive:
            for entry in archive.namelist():
                if not (workspace/entry).resolve().is_relative_to(workspace):
                    raise ValueError("Unexpected archive entry")
            archive.extractall(workspace)
        for line in (workspace/"SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
            digest,path=line.split("  ",1)
            assert digest==hashes((workspace/path).read_bytes())
        for script in ANALYSES:
            proc=subprocess.run([sys.executable,"-s",f"reproduction/{script}.py",loc],
                cwd=workspace,env=env,capture_output=True,text=True,encoding="utf-8",timeout=150)
            if proc.returncode:
                raise RuntimeError(f"{script} offline failed\n"+proc.stderr[-1600:])
            print("Rebuilt",script,flush=True)
        source=ROOT/loc/"analysis"
        saved=workspace/loc/"analysis"
        for f in source.glob("*.csv"):
            assert f.read_bytes()==(saved/f.name).read_bytes(),f.name
        for f in source.glob("*.json"):
            assert json.loads(f.read_text(encoding="utf-8"))==json.loads((saved/f.name).read_text(encoding="utf-8")),f.name
        print("All CSV and JSON outputs agree after extraction.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--check",action="store_true",help="Rebuild offline in an isolated temporary working copy")
    args=p.parse_args()
    result,directory=package(args.root)
    if args.check:
        test_rebuild(result,directory)
