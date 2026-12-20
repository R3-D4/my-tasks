"""
Run one TEP scenario under either Ricker's controller or the simulator's
built-in decentralised controller, with scheduled setpoint changes and
disturbances. Records every 3 min (180 s).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

XMEAS = [f"XMEAS{i}" for i in range(1, 42)]
XMV = [f"XMV{i}" for i in range(1, 13)]

# Downs & Vogel (1993) Table 9 operating cost
C_PURGE = np.array([2.206, 0.0, 6.177, 22.06, 14.56, 17.89, 30.44, 22.94])  # A..H
C_PROD = np.array([22.06, 14.56, 17.89])                                      # D, E, F


def operating_cost(x):
    """$/h, Downs & Vogel Table 9 (base case 170.6 $/h). x = XMEAS (0-based)."""
    purge = 44.79 * x[9] * np.dot(C_PURGE, x[28:36] / 100)
    prod = 9.21 * x[16] * np.dot(C_PROD, x[36:39] / 100)
    return purge + prod + 0.0536 * x[19] + 0.0318 * x[18]


def run(controller: str, events: list, hours: float, seed: int = 4651207995,
        record_s: int = 180, agitator: float | None = None):
    """events: list of (t_h, kind, key, value)
         kind 'idv' -> key = IDV number, value = 0/1
         kind 'sp'  -> key in {'prod','P','LR','TR','G','yA','yAC'} (Ricker only)
    """
    from tep import TEPSimulator
    from ricker_controller import RickerController

    sim = TEPSimulator(random_seed=seed, backend="python")
    sim.initialize()
    if controller == "ricker":
        sim.controller = RickerController()
    ev = sorted(events, key=lambda e: e[0])
    n = int(round(hours * 3600))
    rows, shutdown_t = [], None
    k = 0
    for step in range(n + 1):
        tnow = step / 3600
        while k < len(ev) and tnow >= ev[k][0]:
            _, kind, key, val = ev[k]
            if kind == "idv":
                sim.set_disturbance(key, val)
            elif kind == "sp":
                if controller == "ricker":
                    sim.controller.set_target(key, val)
                else:
                    base_sp(sim.controller, key, val)
            k += 1
        if step % record_s == 0:
            x = sim.get_measurements()
            m = sim.get_manipulated_vars()
            rec = [tnow, *x, *m, operating_cost(x)]
            c = sim.controller
            if controller == "ricker" and getattr(c, "ready", False):
                rec += [c.Fp, c.sp_eff["prod"], c.sp_eff["P"], c.sp_eff["LR"],
                        c.sp_eff["G"], c.Ts_sp, c.Fp_or]
            else:
                rec += [np.nan] * 7
            rows.append(rec)
        if step < n and not sim.step():
            shutdown_t = tnow
            break
    cols = ["time_h", *XMEAS, *XMV, "cost", "Fp", "sp_prod", "sp_P", "sp_LR",
            "sp_G", "sp_Tsep", "Fp_override"]
    df = pd.DataFrame(rows, columns=cols)
    df.attrs["shutdown_h"] = shutdown_t
    return df


def base_sp(ctrl, key, val):
    """Setpoint changes for the simulator's built-in controller (where it has
    an equivalent loop). It has no production or reactor-pressure loop."""
    idx = {"LR": 16, "TR": 17}
    if key in idx:
        ctrl.setpoints[idx[key]] = val
        if key == "LR":
            ctrl.ctrl17.setpoint = val
        if key == "TR":
            ctrl.ctrl18.setpoint = val


if __name__ == "__main__":
    import time
    t0 = time.time()
    d = run("ricker", [], float(sys.argv[1]) if len(sys.argv) > 1 else 2.0)
    print(time.time() - t0, "s, shutdown:", d.attrs["shutdown_h"])
    cols = ["time_h", "XMEAS7", "XMEAS8", "XMEAS9", "XMEAS12", "XMEAS15", "XMEAS17",
            "XMEAS40", "XMV6", "XMV10", "XMV11", "cost", "Fp"]
    print(d[cols].iloc[::max(1, len(d) // 15)].round(3).to_string())
