#!/usr/bin/env python3
"""Run the experiment suite task by task, keeping results and logs.

    python -m experiments.run --list
    python -m experiments.run --model M --data D --run r1            # all tasks
    python -m experiments.run --model M --data D --run r1 --tasks 3 5-8
    python -m experiments.run --run r1 --status

Layout: results/experiments/<run>/{run.log,index.json,INDEX.md,task_XX_name/{run.log,result.json,...}}
Finished tasks are skipped on rerun unless --force is given.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import torch

from experiments import tasks_analysis, tasks_eval  # noqa: F401  (registers tasks)
from experiments.core import TASKS, Blocked, Ctx, clean
from experiments.lm import pick_device
from memflow.config import MemFlowConfig

FMT = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S")


def parse_ids(spec):
    if not spec:
        return [t.id for t in TASKS]
    ids = []
    for s in spec:
        for part in s.split(","):
            lo, _, hi = part.partition("-")
            ids += range(int(lo), int(hi or lo) + 1)
    bad = [i for i in ids if not 0 <= i < len(TASKS)]
    if bad:
        sys.exit(f"unknown task id(s): {bad}")
    return ids


def tdir(run, t):
    return run / f"task_{t.id:02d}_{t.name}"


def load(run, t):
    f = tdir(run, t) / "result.json"
    return json.loads(f.read_text()) if f.exists() else {"status": "pending"}


def write_index(run):
    rows = []
    for t in TASKS:
        r = load(run, t)
        rows.append({"id": t.id, "name": t.name, "ref": t.ref, "title": t.title, "evidence": t.evidence,
                     "status": r["status"], "seconds": r.get("seconds"), "error": r.get("error")})
    (run / "index.json").write_text(json.dumps(rows, indent=2))
    md = ["| id | task | ref | evidence | status | s |", "|---|---|---|---|---|---|"]
    md += [f"| {r['id']} | {r['name']} | {r['ref']} | {r['evidence']} | {r['status']} | {'' if r['seconds'] is None else r['seconds']} |" for r in rows]
    (run / "INDEX.md").write_text("\n".join(md) + "\n")
    return rows


def main(argv=None):
    d = MemFlowConfig()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--run", default=datetime.now().strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--root", default="results/experiments")
    ap.add_argument("--model")
    ap.add_argument("--extra-models", nargs="*", default=[])
    ap.add_argument("--data", help="directory of LongBench JSONL files")
    ap.add_argument("--traces", help="reuse an existing trace directory")
    ap.add_argument("--scale", choices=["small", "full"], default="small")
    ap.add_argument("--device", default=pick_device())
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kappa", type=float, default=d.aepd_kappa)
    ap.add_argument("--delta0", type=float, default=d.aepd_delta0)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    run = Path(a.root) / a.run

    if a.list:
        for t in TASKS:
            print(f"{t.id:>3}  {t.name:<18} {t.ref:<28} {t.evidence:<17} {t.title}")
        return 0
    if a.status:
        for r in write_index(run):
            print(f"{r['id']:>3}  {r['name']:<18} {r['status']:<8} {r['error'] or ''}")
        return 0

    run.mkdir(parents=True, exist_ok=True)
    cfgf = run / "config.json"
    keys = ("model", "extra_models", "data", "traces", "scale", "device", "seed", "kappa", "delta0")
    if cfgf.exists():
        saved = json.loads(cfgf.read_text())
        if a.model and a.model != saved["model"]:
            sys.exit(f"run {a.run} was created with a different model; choose another --run")
        for k in keys:
            setattr(a, k, saved[k])
    elif not (a.model and a.data):
        sys.exit("--model and --data are required for a new run")
    else:
        cfgf.write_text(json.dumps({k: getattr(a, k) for k in keys}, indent=2))

    c = Ctx(a, run)
    log = c.log
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(run / "run.log"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(FMT)
        log.addHandler(h)

    failed = 0
    for i in parse_ids(a.tasks):
        t = TASKS[i]
        if not a.force and load(run, t)["status"] == "done":
            log.info("[%d] %s already done, skipping", t.id, t.name)
            continue
        c.dir = tdir(run, t)
        c.dir.mkdir(exist_ok=True)
        h = logging.FileHandler(c.dir / "run.log")
        h.setFormatter(FMT)
        log.addHandler(h)
        torch.manual_seed(a.seed)
        log.info("=== [%d] %s (%s) — %s [%s] ===", t.id, t.name, t.ref, t.title, t.evidence)
        rec = {"id": t.id, "name": t.name, "ref": t.ref, "evidence": t.evidence,
               "started": datetime.now().isoformat(timespec="seconds"), "status": "running"}
        out = c.dir / "result.json"
        if out.exists():  # keep earlier results when a task is rerun
            with open(c.dir / "history.jsonl", "a") as fh:
                fh.write(json.dumps(json.loads(out.read_text()), ensure_ascii=False) + "\n")
        out.write_text(json.dumps(rec))
        t0 = time.time()
        try:
            rec["result"] = clean(t.fn(c))
            rec["status"] = "done"
        except Blocked as e:
            rec.update(status="blocked", error=str(e))
            log.warning("blocked: %s", e)
        except Exception as e:  # keep going; the failure is recorded
            failed += 1
            rec.update(status="failed", error=f"{type(e).__name__}: {e}")
            log.error(traceback.format_exc())
        rec["seconds"] = round(time.time() - t0, 1)
        out.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        if rec["status"] == "done":
            log.info("result: %s", json.dumps(rec["result"], ensure_ascii=False)[:1500])
        log.info("=== [%d] %s in %.1fs ===", t.id, rec["status"], rec["seconds"])
        log.removeHandler(h)
        h.close()
        write_index(run)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
