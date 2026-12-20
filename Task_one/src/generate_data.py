"""
Generate Tennessee Eastman Process (TEP) datasets with the course simulator
(jkitchin/tennessee-eastman-profbraatz, pure-Python backend, closed-loop
decentralised control).

Datasets (3-min sampling = 180 one-second integration steps, Braatz convention):
  normal_train_r{1..3}.csv   48 h fault-free, used ONLY to fit the detector
  normal_val_r1.csv          48 h fault-free, used ONLY to set alarm limits
  normal_test_r{1..3}.csv    48 h fault-free, independent test (false alarms)
  fault{01..20}_test_r{1..3}.csv
                             48 h, fault introduced at t = 8 h (sample 160),
                             independent random seeds for every run

Every run uses its own random seed, so test data is never seen during training
or threshold calibration.

Usage:
  python src/generate_data.py            # full set (~25 min on 10 cores)
  python src/generate_data.py --quick    # 2 h smoke test
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

DURATION_H = 48.0
ONSET_H = 8.0
RECORD_INTERVAL = 180          # steps of 1 s -> 3 min
N_FAULTS = 20                  # IDV(1)..IDV(20) available in the simulator
N_TEST_REPS = 3

XMEAS = [f"XMEAS{i}" for i in range(1, 42)]
XMV = [f"XMV{i}" for i in range(1, 13)]


def seed_for(kind: str, fault: int, rep: int) -> int:
    """Deterministic, distinct, large odd seeds for the Fortran-style RNG."""
    base = {"train": 1_000_000_000, "val": 1_500_000_000, "test": 2_000_000_000}[kind]
    return base + 104_729 * fault + 7_919 * rep + 1


def run_one(job):
    kind, fault, rep, duration = job
    from tep import TEPSimulator  # import inside worker (Windows spawn)

    seed = seed_for(kind, fault, rep)
    sim = TEPSimulator(random_seed=seed, backend="python")
    sim.initialize()
    dist = {fault: (ONSET_H, 1)} if fault > 0 else None
    t0 = time.time()
    res = sim.simulate(duration_hours=duration, disturbances=dist,
                       record_interval=RECORD_INTERVAL)
    df = pd.DataFrame(np.hstack([res.measurements, res.manipulated_vars]),
                      columns=XMEAS + XMV)
    df.insert(0, "time_h", np.round(res.time, 6))
    df = df.iloc[1:].reset_index(drop=True)      # drop t = 0 initial point
    df.insert(1, "fault_active",
              ((df["time_h"] > ONSET_H + 1e-9) & (fault > 0)).astype(int) * fault)

    name = (f"fault{fault:02d}_test_r{rep}" if kind == "test" and fault > 0
            else f"normal_{kind}_r{rep}")
    df.to_csv(DATA / f"{name}.csv", index=False, float_format="%.6g")
    return dict(file=f"{name}.csv", kind=kind, fault=fault, rep=rep, seed=seed,
                samples=len(df), shutdown=bool(res.shutdown),
                shutdown_time_h=None if res.shutdown_time is None else float(res.shutdown_time),
                wall_s=round(time.time() - t0, 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="2 h runs, faults 1-2 only")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = ap.parse_args()

    duration = 2.0 if args.quick else DURATION_H
    faults = [1, 2] if args.quick else list(range(1, N_FAULTS + 1))
    DATA.mkdir(exist_ok=True)

    jobs = [("train", 0, r, duration) for r in (1, 2, 3)]
    jobs += [("val", 0, 1, duration)]
    jobs += [("test", 0, r, duration) for r in range(1, N_TEST_REPS + 1)]
    jobs += [("test", f, r, duration) for f in faults for r in range(1, N_TEST_REPS + 1)]
    # longest-first is irrelevant (all equal); keep fault order for readability
    print(f"{len(jobs)} runs x {duration} h on {args.workers} workers", flush=True)

    t0 = time.time()
    meta = []
    with Pool(args.workers) as pool:
        for m in pool.imap_unordered(run_one, jobs):
            meta.append(m)
            print(f"[{len(meta):3d}/{len(jobs)}] {m['file']:28s} n={m['samples']:4d} "
                  f"shutdown={m['shutdown']} ({m['wall_s']} s)", flush=True)

    meta.sort(key=lambda m: (m["kind"], m["fault"], m["rep"]))
    info = dict(simulator="jkitchin/tennessee-eastman-profbraatz (python backend, closed loop)",
                duration_h=duration, fault_onset_h=ONSET_H, sample_interval_min=3,
                columns=["time_h", "fault_active"] + XMEAS + XMV, runs=meta,
                total_wall_s=round(time.time() - t0, 1))
    (DATA / "metadata.json").write_text(json.dumps(info, indent=2))
    print(f"done in {info['total_wall_s']} s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
