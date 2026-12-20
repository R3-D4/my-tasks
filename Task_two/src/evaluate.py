"""
Performance evaluation for Activity 2.

Metrics per run (after the change at t = 2 h):
  * shutdown (time, if any)
  * production (XMEAS 17): mean, std, max |deviation| from target, % time within +/-5 %
  * %G in product (XMEAS 40): std, max |deviation| from target (spec: +/-5 mol %)
  * reactor pressure (XMEAS 7): max, max |deviation| from setpoint (spec < 2895 kPa
    normal, 3000 kPa shutdown)
  * reactor temperature: max |deviation|
  * reactor / separator / stripper levels: min, max (normal limits 50-100, 30-100, 30-100 %)
  * feed valve variability: std of XMV 1-4
  * mean operating cost ($/h, Downs & Vogel Table 9)

Usage: python src/evaluate.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
T0 = 2.0
BASE = dict(prod=22.949, P=2705.0, G=53.724, LR=75.0, TR=120.40)

C_R, C_B = "#257de0", "#f47230"        # Ricker, built-in
C_INK, C_INK2, C_GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 8.5, "axes.edgecolor": C_INK2, "axes.labelcolor": C_INK2,
    "xtick.color": C_INK2, "ytick.color": C_INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": C_GRID,
    "grid.linewidth": 0.6, "axes.titlesize": 8.5, "axes.titlecolor": C_INK,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def target(df, key):
    col = {"prod": "sp_prod", "P": "sp_P", "G": "sp_G", "LR": "sp_LR"}.get(key)
    if col and col in df and df[col].notna().any():
        return df[col].ffill().bfill().to_numpy()
    return np.full(len(df), BASE[key])


def metrics(df):
    x = df[df.time_h > T0]
    prod_t = target(df, "prod")[df.time_h > T0]
    G_t = target(df, "G")[df.time_h > T0]
    P_t = target(df, "P")[df.time_h > T0]
    dprod = x.XMEAS17 - prod_t
    return dict(
        shutdown_h=df.attrs.get("shutdown_h"),
        hours_run=round(float(df.time_h.iloc[-1]), 2),
        prod_mean=x.XMEAS17.mean(), prod_std=x.XMEAS17.std(),
        prod_maxdev_pct=100 * np.abs(dprod / prod_t).max(),
        prod_within5_pct=100 * np.mean(np.abs(dprod / prod_t) <= 0.05),
        G_std=x.XMEAS40.std(), G_maxdev=np.abs(x.XMEAS40 - G_t).max(),
        P_max=x.XMEAS7.max(), P_maxdev=np.abs(x.XMEAS7 - P_t).max(),
        TR_maxdev=np.abs(x.XMEAS9 - BASE["TR"]).max(),
        LR_min=x.XMEAS8.min(), LR_max=x.XMEAS8.max(),
        LS_min=x.XMEAS12.min(), LS_max=x.XMEAS12.max(),
        LST_min=x.XMEAS15.min(), LST_max=x.XMEAS15.max(),
        feed_valve_std=np.mean([x[f"XMV{i}"].std() for i in (1, 2, 3, 4)]),
        cost_mean=x.cost.mean(),
    )


def load(f):
    df = pd.read_csv(DATA / f)
    return df


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    meta = json.loads((DATA / "metadata.json").read_text())
    rows, runs = [], {}
    for m in meta:
        df = load(m["file"])
        df.attrs["shutdown_h"] = m["shutdown_h"]
        runs[(m["controller"], m["scenario"])] = df
        rows.append(dict(controller=m["controller"], scenario=m["scenario"], **metrics(df)))
    tab = pd.DataFrame(rows).sort_values(["scenario", "controller"])
    tab.to_csv(RES / "metrics_all.csv", index=False)
    pd.set_option("display.width", 250)
    print(tab.round(2).to_string(index=False))

    # settling of setpoint tests: time after which CV stays within band of new target
    st = []
    for sc, key, col, band in (("prod_-15pct", "prod", "XMEAS17", 0.01 * BASE["prod"]),
                               ("prod_+15pct", "prod", "XMEAS17", 0.01 * BASE["prod"]),
                               ("P_-60kPa", "P", "XMEAS7", 10.0),
                               ("G_-10mol", "G", "XMEAS40", 1.0)):
        d = runs.get(("ricker", sc))
        if d is None:
            continue
        final = {"prod": d.sp_prod.iloc[-1], "P": d.sp_P.iloc[-1], "G": d.sp_G.iloc[-1]}[key]
        y = d[col].rolling(5, center=True, min_periods=1).mean().to_numpy()
        out = np.abs(y - final) > band
        idx = np.where(out)[0]
        ts = d.time_h.iloc[idx[-1] + 1] - T0 if len(idx) and idx[-1] + 1 < len(d) else np.nan
        st.append(dict(scenario=sc, variable=col, new_target=final, band=band,
                       settling_h=ts))
    pd.DataFrame(st).to_csv(RES / "settling_times.csv", index=False)
    print(pd.DataFrame(st).round(2))

    fig_setpoints(runs)
    fig_disturbances(runs)
    fig_summary(tab)
    write_md(tab)


def _panel(ax, d, col, color, lw=0.9, label=None):
    ax.plot(d.time_h, d[col], color=color, lw=lw, label=label)


def fig_setpoints(runs):
    sc = [("prod_-15pct", "Production −15 %"), ("prod_+15pct", "Production +15 %"),
          ("P_-60kPa", "Reactor pressure −60 kPa"), ("G_-10mol", "%G in product −10 mol %")]
    var = [("XMEAS17", "sp_prod", "Production (m³/h)"), ("XMEAS40", "sp_G", "G in product (mol %)"),
           ("XMEAS7", "sp_P", "Reactor pressure (kPa)"), ("XMEAS8", "sp_LR", "Reactor level (%)"),
           ("cost", None, "Operating cost ($/h)")]
    fig, axes = plt.subplots(len(var), len(sc), figsize=(11, 10), sharex=True)
    for j, (s, title) in enumerate(sc):
        d = runs.get(("ricker", s))
        if d is None:
            continue
        for i, (c, spc, lab) in enumerate(var):
            ax = axes[i, j]
            _panel(ax, d, c, C_R)
            if spc:
                ax.plot(d.time_h, d[spc], color=C_INK, ls="--", lw=0.9)
            if i == 0:
                ax.set_title(title, loc="left")
            if j == 0:
                ax.set_ylabel(lab)
            ax.grid(axis="x", visible=False)
        axes[-1, j].set_xlabel("Time (h)")
    fig.suptitle("Ricker structure — setpoint changes at t = 2 h (dashed = setpoint, ramp-limited)",
                 x=0.01, ha="left", color=C_INK)
    fig.tight_layout()
    fig.savefig(FIG / "setpoint_tests.png")
    plt.close(fig)


def fig_disturbances(runs):
    sc = ["IDV1", "IDV4", "IDV6", "IDV8", "IDV13", "IDV12+15"]
    var = [("XMEAS17", "Production (m³/h)"), ("XMEAS40", "G in product (mol %)"),
           ("XMEAS7", "Reactor pressure (kPa)"), ("cost", "Cost ($/h)")]
    fig, axes = plt.subplots(len(var), len(sc), figsize=(13, 8), sharex=True)
    for j, s in enumerate(sc):
        for ctrl, col in (("builtin", C_B), ("ricker", C_R)):
            d = runs.get((ctrl, s))
            if d is None:
                continue
            for i, (c, lab) in enumerate(var):
                lbl = {"ricker": "Ricker (1996)", "builtin": "Simulator built-in"}[ctrl]
                _panel(axes[i, j], d, c, col, label=lbl if (i == 0 and j == 0) else None)
            if d.time_h.iloc[-1] < 47.9:
                for i in range(len(var)):
                    axes[i, j].axvline(d.time_h.iloc[-1], color=col, ls=":", lw=1)
                axes[2, j].text(d.time_h.iloc[-1], axes[2, j].get_ylim()[1], " shutdown",
                                color=C_INK2, fontsize=7, va="top")
        axes[0, j].set_title(s.replace("IDV", "IDV(") + ")" if "+" not in s
                             else "IDV(12)+IDV(15)", loc="left")
        for i, (c, lab) in enumerate(var):
            axes[i, j].grid(axis="x", visible=False)
            if j == 0:
                axes[i, j].set_ylabel(lab)
        axes[-1, j].set_xlabel("Time (h)")
    for j in range(len(sc)):
        axes[2, j].axhline(3000, color=C_INK, ls="--", lw=0.8)
    axes[2, 0].text(1, 3000, "shutdown 3000 kPa", fontsize=7, color=C_INK2, va="bottom")
    fig.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(FIG / "disturbance_comparison.png")
    plt.close(fig)


def fig_summary(tab):
    dist = [s for s in tab.scenario.unique() if s.startswith("IDV")]
    dist = sorted(dist, key=lambda s: int(s[3:].split("+")[0]))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    x = np.arange(len(dist))
    for ax, col, lab in ((axes[0], "prod_std", "Production std (m³/h)"),
                         (axes[1], "G_std", "%G std (mol %)")):
        for k, (ctrl, c) in enumerate((("ricker", C_R), ("builtin", C_B))):
            v = [tab[(tab.scenario == s) & (tab.controller == ctrl)][col].squeeze()
                 for s in dist]
            ax.bar(x + (k - 0.5) * 0.38, v, 0.36, color=c, edgecolor="white", lw=0.5,
                   label={"ricker": "Ricker (1996)", "builtin": "Simulator built-in"}[ctrl])
        ax.set_xticks(x, [s.replace("IDV", "") for s in dist])
        ax.set_xlabel("Disturbance IDV")
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "variability_summary.png")
    plt.close(fig)


def write_md(tab):
    cols = ["controller", "scenario", "shutdown_h", "prod_mean", "prod_std", "prod_within5_pct",
            "G_std", "G_maxdev", "P_max", "LS_min", "LST_min", "cost_mean"]
    t = tab[cols].copy()
    t["shutdown_h"] = t.shutdown_h.apply(lambda v: "—" if pd.isna(v) else f"{v:.1f}")
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in t.iterrows():
        cells = [f"{v:.2f}" if isinstance(v, float) else str(v) for v in r.values]
        lines.append("| " + " | ".join(cells) + " |")
    (RES / "metrics_table.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
