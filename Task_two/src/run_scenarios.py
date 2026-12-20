"""
Run all Activity-2 scenarios in parallel and save one CSV per run to data/.

Setpoint tests follow Downs & Vogel (1993) Table 7 / Ricker (1996) Figs 6-8
(change at t = 2 h). Disturbance tests apply IDV(k) at t = 2 h under both
Ricker's controller and the simulator's built-in decentralised controller.

Usage:  python src/run_scenarios.py [--hours 48] [--only name1,name2]
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

T0 = 2.0
BASE = dict(prod=22.949, P=2705.0, G=53.724)

SETPOINT = {   # Ricker controller only (built-in controller has no such loops)
    "normal":      [],
    "prod_-15pct": [(T0, "sp", "prod", 0.85 * BASE["prod"])],
    "prod_+15pct": [(T0, "sp", "prod", 1.15 * BASE["prod"])],
    "prod_max":    [(T0, "sp", "prod", 1.40 * BASE["prod"])],
    "P_-60kPa":    [(T0, "sp", "P", BASE["P"] - 60)],
    "G_-10mol":    [(T0, "sp", "G", BASE["G"] - 10)],
}
DIST = {f"IDV{k}": [(T0, "idv", k, 1)] for k in (1, 2, 4, 5, 6, 7, 8, 11, 13, 14)}
DIST["IDV12+15"] = [(T0, "idv", 12, 1), (T0, "idv", 15, 1)]
DIST["normal"] = []


def jobs(hours):
    out = [("ricker", n, ev, hours) for n, ev in SETPOINT.items()]
    out += [("ricker", n, ev, hours) for n, ev in DIST.items() if n != "normal"]
    out += [("builtin", n, ev, hours) for n, ev in DIST.items()]
    return out


def work(job):
    from simulate import run
    ctrl, name, ev, hours = job
    t0 = time.time()
    df = run(ctrl, ev, hours)
    f = f"{ctrl}__{name}.csv"
    df.to_csv(DATA / f, index=False, float_format="%.6g")
    return dict(file=f, controller=ctrl, scenario=name, events=ev, hours=hours,
                shutdown_h=df.attrs["shutdown_h"], wall_s=round(time.time() - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=48.0)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    DATA.mkdir(exist_ok=True)
    js = jobs(a.hours)
    if a.only:
        keep = a.only.split(",")
        js = [j for j in js if f"{j[0]}__{j[1]}" in keep]
    print(f"{len(js)} runs x {a.hours} h", flush=True)
    meta = []
    with Pool(a.workers) as p:
        for m in p.imap_unordered(work, js):
            meta.append(m)
            print(f"[{len(meta)}/{len(js)}] {m['file']:32s} shutdown={m['shutdown_h']} "
                  f"({m['wall_s']} s)", flush=True)
    mf = DATA / "metadata.json"
    old = json.loads(mf.read_text()) if mf.exists() else []
    names = {m["file"] for m in meta}
    allm = [m for m in old if m["file"] not in names] + meta
    mf.write_text(json.dumps(sorted(allm, key=lambda m: m["file"]), indent=1))


if __name__ == "__main__":
    main()
