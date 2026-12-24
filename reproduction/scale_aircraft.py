"""Aircraft Landing: official LACE search with fixed manifest split, traces and replay.

Only the data source, OpenAI transport, and dispatch/recording layers are local.
The upstream generation, O1-O7, scoring, CPI, and selection functions are used.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import sysconfig
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
os.environ["LACE_NO_TOOLS"] = "0"
import numpy as np
from scripts import run_lace as cli
from reproduction.level3_demo import read_key
from reproduction.openai_client import DirectOpenAI
from lace.evolution.cpi import PENALTY, compute_cpi
from problems.aircraft_landing.spec import SPEC

ev = importlib.import_module("lace.evolution.evolve")
MODEL = "gpt-5.4-mini"
BASE = ROOT / "runs" / "aircraft_landing"
SPEC_NAME = "problems.aircraft_landing.spec"
SEED = 42


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    os.replace(temp, path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cases():
    entries = load(ROOT / "instances.json")["aircraft_landing"]
    names = [(e["file"], e["case_idx"]) for e in entries]
    if len(set(names)) != 49 or len(entries) != 49:
        raise ValueError("Duplicate or missing Aircraft Landing cases")
    groups = []
    for split, n in (("train", 34), ("test", 15)):
        group = []
        for rec in entries:
            if rec["split"] != split:
                continue
            path = ROOT / "problems/aircraft_landing/instances" / rec["file"]
            source = f"{path}::{rec['case_idx']}"
            data = SPEC.load_data(source)
            group.append(dict(**rec, path=source, planes=data["num_planes"], runways=data["num_runways"]))
        if len(group) != n:
            raise ValueError(f"Wrong count: {split}")
        groups.append(group)
    return groups


# Call the official evaluation worker with the venv libraries. Starting the base
# interpreter directly lets Windows kill the actual solver on a hard timeout.
WORKER = """import sys, random, site
site.addsitedir(sys.argv[1])
sys.path.insert(0, sys.argv[2])
import numpy as np
from lace.evolution._eval_worker_subprocess import main
random.seed(42)
np.random.seed(42)
main()
"""


def run_one(code, path, budget, slack=2.0):
    payload = dict(spec_module_path=SPEC_NAME, code=code, instance_path=path, T_max=budget)
    clean = {k: v for k, v in os.environ.items() if not any(
        x in k.upper() for x in ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL"))}
    clean.update(PYTHONHASHSEED="42", PYTHONUTF8="1", PYTHONNOUSERSITE="1")
    cmd = [sys._base_executable, "-s", "-c", WORKER, sysconfig.get_path("purelib"), str(ROOT)]
    start = time.monotonic()
    try:
        proc = subprocess.run(cmd, input=json.dumps(payload), text=True, encoding="utf-8",
                              errors="replace", env=clean, capture_output=True,
                              cwd=ROOT / "problems/aircraft_landing", timeout=max(5, budget*slack))
    except subprocess.TimeoutExpired:
        return PENALTY, dict(status="hard_timeout", wall_s=round(time.monotonic()-start, 4))
    if proc.returncode:
        return PENALTY, dict(status="subprocess_exit", code=proc.returncode)
    try:
        record = json.loads(proc.stdout.strip().splitlines()[-1])
        info = record["info"]
        info["wall_s"] = round(time.monotonic()-start, 4)
        return float(record["cost"]), info
    except (ValueError, IndexError, KeyError):
        return PENALTY, dict(status="stdout_parse_error")


def parallel_batch(code, paths, budget, workers, progress):
    """Retain input order. Interleave large and small cases for balanced slots."""
    paths = list(paths)
    key = digest(json.dumps([code, paths, budget]))
    record = load(progress) if progress.exists() else dict(key=key, rows=[None]*len(paths))
    if record["key"] != key:
        raise SystemExit(f"Batch identity changed: {progress}")
    rows = record["rows"]
    order = [i for i in range(len(rows)) if rows[i] is None]
    # Spread the five largest (500 aircraft) cases over the batch.
    order.sort(key=lambda i: (i % 5, i // 5))
    if order:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = {pool.submit(run_one, code, paths[i], budget): i for i in order}
            for future in as_completed(pending):
                idx = pending[future]
                cost, info = future.result()
                rows[idx] = [cost, info]
                save(progress, record)
    return np.array([r[0] for r in rows], dtype=float), [r[1] for r in rows]


class RecordedClient(DirectOpenAI):
    """Replay previously completed requests in order only if prompt hashes match."""
    def __init__(self, key, root, cap, mock):
        super().__init__(key, MODEL, 8192, cap, root/"usage.json", effort="low")
        self.root = root
        self.mock = mock
        self.index = 0
        if self.output.exists():
            self.calls = load(self.output)["calls"]

    def _save(self):
        save(self.output, {**self._stats(), "calls": self.calls})

    def chat(self, prompt, system=None):
        self.index += 1
        tag = self.root / "requests" / f"{self.index:03d}.json"
        identity = digest(json.dumps([system, prompt]))
        task = next((s[:110] for s in reversed(prompt.splitlines()) if s.startswith("# Task")), "")
        if tag.exists():
            previous = load(tag)
            if previous["digest"] != identity:
                raise SystemExit(f"Refusing to replay a different prompt {self.index}")
            if "response" in previous:
                self.effort = previous["next_effort"]
                if previous.get("empty"):
                    raise RuntimeError("OpenAI returned no candidate text")
                return previous["response"]
        if self.mock:
            code = (f"# fixture {self.index}\ndef solve(instance, tools, time_limit_s):\n"
                    "    return {'schedule': tools['greedy_target_time_construct']()}\n")
            save(tag, dict(digest=identity, task=task, response=code, next_effort=self.effort))
            return code
        info = dict(digest=identity, task=task, request=self.index, call=len(self.calls)+1, start=utc())
        save(tag, info)
        try:
            response = super().chat(prompt, system)
        except RuntimeError:
            save(tag, dict(**info, response="", empty=True, next_effort=self.effort, end=utc()))
            raise
        save(tag, dict(**info, response=response, next_effort=self.effort, end=utc()))
        return response



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--max-calls", type=int, default=140)
    parser.add_argument("--mock", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.live == args.mock or not args.tag.replace("_", "").isalnum():
        parser.error("Specify exactly one of --mock / --live and a simple tag")
    if not 1 <= args.workers <= 8 or not 1 <= args.max_calls <= 140:
        parser.error("Invalid worker or call limit")
    key = "local-test" if args.mock else read_key("OPENAI_API_KEY")
    if args.live and (not key.startswith("sk-") or key.startswith("sk-or-") or len(key) < 21):
        raise SystemExit("Missing official OpenAI credential")
    root = BASE / args.tag
    root.mkdir(exist_ok=args.resume, parents=True)
    if (root / "complete.json").exists():
        raise SystemExit("Already completed")
    train, test = cases()
    n, iters, tmax = 10, 6, 10
    if args.mock:
        train, test = train[:2], test[:1]
        n, iters, tmax = 2, 1, 2
    paths = [e["path"] for e in train+test]
    split = dict(train=train, test=test)
    config = dict(mock=args.mock, seed=SEED, portfolio=n, iterations=iters, budget=tmax,
                  engine="fixture" if args.mock else MODEL, workers=args.workers, cap=args.max_calls,
                  repository=subprocess.check_output(["git","rev-parse","HEAD"], cwd=ROOT, text=True).strip(),
                  manifest_hash=digest((ROOT/"instances.json").read_text(encoding="utf-8")))
    if args.resume:
        if load(root / "config.json") != config or load(root / "split.json") != split:
            raise SystemExit("Changed config or split")
    else:
        save(root / "config.json", config)
        save(root / "split.json", split)
        save(root / "start.json", dict(utc=utc()))
    api = RecordedClient(key, root, args.max_calls, args.mock)
    random.seed(SEED)
    np.random.seed(SEED)
    original_initial = cli.evaluate_portfolio
    original_test = cli.evaluate_on_test
    original_select = ev.milp_select
    original_repair = ev.run_with_repair
    original_log = ev._log_iteration
    batch_id = smoke_id = selection_id = attempt_id = 0
    accepted = []

    def smoke(spec_module_path, code, instance_path, T_max, hard_kill_slack=2.0):
        nonlocal smoke_id
        smoke_id += 1
        target = root / "smoke" / f"{smoke_id:03d}.json"
        identity = digest(json.dumps([code, instance_path, T_max]))
        if target.exists():
            data = load(target)
            if identity != data["digest"]:
                raise SystemExit("Smoke identity mismatch")
            return data["cost"], data["info"]
        cost, info = run_one(code, instance_path, T_max, hard_kill_slack)
        save(target, dict(digest=identity, cost=cost, info=info, call=api.index))
        print(utc(), "smoke", smoke_id, info["status"], flush=True)
        return cost, info

    def batch(spec, code, instance_paths, T_max, **kwargs):
        nonlocal batch_id
        batch_id += 1
        target = root / "evaluations" / f"{batch_id:03d}.json"
        results, infos = parallel_batch(code, instance_paths, T_max, args.workers, target)
        print(utc(), f"batch={batch_id} round={selection_id+1} feasible={sum(results < PENALTY)}/{len(results)}", flush=True)
        return results, infos

    def initial(*aa, **kw):
        matrix, info = original_initial(*aa, **kw)
        save(root / "initial_results.json", dict(F=matrix.tolist(), infos=info))
        return matrix, info

    def repaired(*aa, **kw):
        nonlocal attempt_id
        attempt_id += 1
        result = original_repair(*aa, **kw)
        ok, code, vector, stats = result
        save(root / "attempts" / f"{attempt_id:03d}.json", dict(iteration=selection_id+1,
            ok=bool(ok), code=code, F=vector.tolist(), stats=stats, last_batch=batch_id))
        if ok:
            accepted.append(code)
        return result

    def select(matrix, n_select, **kw):
        nonlocal selection_id
        selection_id += 1
        if len(accepted) != n:
            raise SystemExit("Unexpected number of accepted candidates")
        target = root / "pools" / f"{selection_id:02d}.json"
        if target.exists():
            data = load(target)
            if data["new_codes"] != accepted or not np.array_equal(matrix, data["F"]):
                raise SystemExit("Replay pool changed")
            chosen = data["selected"]
        else:
            chosen = original_select(matrix, n_select=n_select, **kw)
            save(target, dict(F=matrix.tolist(), selected=chosen, new_codes=accepted, utc=utc()))
        accepted.clear()
        return chosen

    def log_iteration(directory, iteration, payload):
        target = Path(directory) / f"iter_{iteration:04d}.json"
        if target.exists():
            archived = load(target)
            if archived["cpi"] != payload["cpi"]:
                raise SystemExit("Replay CPI mismatch")
            payload.update(archived)
        original_log(directory, iteration, payload)
        print(utc(), "ROUND", iteration, "CPI", payload["cpi"], "calls", api.index, flush=True)

    def test_once(*aa, **kw):
        result = original_test(*aa, **kw)
        save(root / "test_results.json", result)
        return result

    cli.collect_instances = lambda *a, **k: paths
    cli.OpenRouterClient = lambda **k: api
    cli.evaluate_portfolio = initial
    cli.evaluate_on_test = test_once
    ev.evaluate_one_subprocess = smoke
    ev.evaluate_code_on_instances = batch
    ev.run_with_repair = repaired
    ev.milp_select = select
    ev._log_iteration = log_iteration
    sys.argv = ["scripts/run_lace.py", "--problem", "aircraft_landing", "--N", str(n),
                "--I-iter", str(iters), "--n-train", str(len(train)), "--n-test", str(len(test)),
                "--T-max", str(tmax), "--seed", str(SEED), "--n-workers", "1",
                "--model", MODEL, "--run-tag", args.tag, "--api-key", "in-memory"]
    print(utc(), "START", config, flush=True)
    try:
        cli.main()
        history = load(root / "history.json")
        if len(history) != iters or selection_id != iters:
            raise SystemExit("Incomplete selection history")
        result = load(root / "test_results.json")
        save(root / "complete.json", dict(utc=utc(), dev_cpi=history[-1]["cpi"],
             test_cpi=result["cpi_test"], batches=batch_id, smoke=smoke_id, requests=api.index))
        print(utc(), "COMPLETE", load(root / "complete.json"), flush=True)
    finally:
        api.close()


if __name__ == "__main__":
    main()
