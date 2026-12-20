"""
Train, calibrate and evaluate the fault detectors on the generated TEP data.

  1. Fit PCA / DPCA on normal_train_r*.csv            (normal data only)
  2. Set alarm limits on normal_val_r1.csv            (independent normal run)
  3. Run every detector blind on every test file      (no fault identity given)
  4. Compute detection rate, false alarm rate and detection delay per fault
  5. Write results/*.csv, results/*.md and figures/*.png
  6. Cross-check DPCA on the Braatz benchmark files shipped with the simulator

Usage:  python src/evaluate.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detectors import PCADetector, ThresholdDetector  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
BENCH = ROOT / "external" / "tennessee-eastman-profbraatz-master" / "data"

ONSET_H = 8.0
DT_MIN = 3.0
PERSIST = 6            # consecutive alarms needed to declare detection (Russell et al.)
TARGET_FAR = 0.01      # per-sample false-alarm rate used to set the limits
N_FAULTS = 20

FAULT_DESC = {
    1: "A/C feed ratio, B comp. const (step)", 2: "B comp., A/C ratio const (step)",
    3: "D feed temperature (step)", 4: "Reactor CW inlet temp. (step)",
    5: "Condenser CW inlet temp. (step)", 6: "A feed loss (step)",
    7: "C header pressure loss (step)", 8: "A, B, C feed composition (random)",
    9: "D feed temperature (random)", 10: "C feed temperature (random)",
    11: "Reactor CW inlet temp. (random)", 12: "Condenser CW inlet temp. (random)",
    13: "Reaction kinetics (slow drift)", 14: "Reactor CW valve (sticking)",
    15: "Condenser CW valve (sticking)", 16: "Unknown", 17: "Unknown",
    18: "Unknown", 19: "Unknown", 20: "Unknown",
}

# palette: validated categorical slots 1-3 + text inks (dataviz reference palette)
C_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
C_INK, C_INK2, C_GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": C_INK2, "axes.labelcolor": C_INK2,
    "xtick.color": C_INK2, "ytick.color": C_INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": C_GRID,
    "grid.linewidth": 0.6, "axes.titlesize": 9, "axes.titlecolor": C_INK,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})

DETECTORS = {
    "PCA":     dict(lags=0, window=1),
    "DPCA":    dict(lags=2, window=1),
    "MW-DPCA": dict(lags=2, window=10),   # 30-min moving average of statistics
    "Baseline": None,                     # course-notebook 3-sigma on XMEAS(7)
}


def load(name: str) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(DATA / name)
    return df.iloc[:, 2:].to_numpy(float), df["time_h"].to_numpy()


def first_persistent(alarm: np.ndarray, start: int, k: int) -> int | None:
    run = 0
    for i in range(start, len(alarm)):
        run = run + 1 if alarm[i] else 0
        if run == k:
            return i - k + 1
    return None


def evaluate_run(det, X, t, faulty: bool):
    a, s = det.alarms(X)
    pre = t <= ONSET_H + 1e-9 if faulty else np.ones(len(t), bool)
    post = ~pre
    r = {"n_normal": int(pre.sum()), "fa_any": int(a["any"][pre].sum())}
    if faulty:
        on = int(np.argmax(post))
        r["n_fault"] = int(post.sum())
        for k in ("T2", "Q", "any"):
            r[f"dr_{k}"] = float(a[k][post].mean())
        i = first_persistent(a["any"], on, PERSIST)
        # delay = time of first sample of the persistent alarm run after onset
        r["delay_min"] = None if i is None else float((t[i] - ONSET_H) * 60.0)
    # persistent false alarms in normal part (would trigger an operator alarm)
    r["false_trips"] = int(first_persistent(a["any"][pre], 0, PERSIST) is not None)
    return r, a, s


def main():
    RES.mkdir(exist_ok=True)
    FIG.mkdir(exist_ok=True)
    meta = json.loads((DATA / "metadata.json").read_text())
    runs = meta["runs"]
    train = [load(r["file"])[0] for r in runs if r["kind"] == "train"]
    Xval, _ = load(next(r["file"] for r in runs if r["kind"] == "val"))
    tests = [r for r in runs if r["kind"] == "test"]
    shutdowns = [r for r in runs if r["shutdown"]]

    # --------------------------------------------------------------- data analysis
    Xtr = np.vstack(train)
    cols = pd.read_csv(DATA / runs[0]["file"], nrows=1).columns[2:]
    const = [c for c, s in zip(cols, Xtr.std(0)) if s < 1e-8]
    summary = {"train_samples": int(Xtr.shape[0]), "variables": int(Xtr.shape[1]),
               "constant_variables_dropped": const,
               "shutdown_runs": [(r["file"], r["shutdown_time_h"]) for r in shutdowns]}

    # ----------------------------------------------------------------- detectors
    dets = {}
    for name, kw in DETECTORS.items():
        d = (ThresholdDetector(name=name) if kw is None else
             PCADetector(name=name, **kw)).fit(train).calibrate(Xval, TARGET_FAR)
        dets[name] = d
        summary[name] = {"lags": d.lags, "window": d.window, "n_pc": d.n_pc,
                         "n_inputs": int(d.mu_.size), "limits": d.lim_,
                         "theoretical_99_limits": d.lim_theory_}
    print(json.dumps(summary, indent=2, default=str))

    rows, store = [], {}
    for r in tests:
        X, t = load(r["file"])
        for name, d in dets.items():
            res, a, s = evaluate_run(d, X, t, r["fault"] > 0)
            rows.append(dict(detector=name, fault=r["fault"], rep=r["rep"],
                             file=r["file"], shutdown=r["shutdown"], **res))
            if r["rep"] == 1:
                store[(name, r["fault"])] = (t, s, a)
    per_run = pd.DataFrame(rows)
    per_run.to_csv(RES / "per_run_metrics.csv", index=False)

    # ------------------------------------------------------- aggregate per fault
    agg = []
    for (name, f), g in per_run[per_run.fault > 0].groupby(["detector", "fault"]):
        dl = g["delay_min"].dropna()
        agg.append(dict(
            detector=name, fault=f, description=FAULT_DESC[f],
            DR_T2=g.dr_T2.mean(), DR_Q=g.dr_Q.mean(), DR=g.dr_any.mean(),
            DR_min=g.dr_any.min(), DR_max=g.dr_any.max(),
            FAR_prefault=g.fa_any.sum() / g.n_normal.sum(),
            delay_min=dl.mean() if len(dl) else np.nan,
            detected_reps=f"{len(dl)}/{len(g)}"))
    agg = pd.DataFrame(agg)
    agg.to_csv(RES / "per_fault_metrics.csv", index=False)

    # overall false alarm rate on ALL normal samples in the test set
    far = (per_run.groupby("detector")[["fa_any", "n_normal", "false_trips"]].sum())
    far["FAR"] = far.fa_any / far.n_normal
    far["runs"] = per_run.groupby("detector").size()
    far.to_csv(RES / "false_alarm_summary.csv")
    print(far)

    # --------------------------------------------------------- markdown tables
    md = ["| Fault | Description | " + " | ".join(
        f"{n} DR (%) | {n} delay (min)" for n in dets) + " |",
        "|---|---|" + "---|---|" * len(dets)]
    for f in range(1, N_FAULTS + 1):
        cells = []
        for n in dets:
            a_ = agg[(agg.detector == n) & (agg.fault == f)].iloc[0]
            if np.isnan(a_.delay_min):
                dly = "n.d."
            else:
                dly = f"{a_.delay_min:.0f}"
                if not a_.detected_reps.startswith("3/"):
                    dly += f" ({a_.detected_reps})"
            cells += [f"{100*a_.DR:.1f}", dly]
        md.append(f"| IDV({f}) | {FAULT_DESC[f]} | " + " | ".join(cells) + " |")
    far_cells = []
    for n in dets:
        far_cells += [f"**FAR {100*far.loc[n,'FAR']:.2f}**", ""]
    md.append("| | **Normal test data** | " + " | ".join(far_cells) + " |")
    (RES / "results_table.md").write_text("\n".join(md), encoding="utf-8")

    # -------------------------------------------------------------- figures
    fig_bar(agg, dets)
    fig_charts(store, dets, "DPCA")
    fig_delay(agg, dets)

    # ------------------------------------------------ benchmark cross-check
    bench = benchmark_check()
    if bench is not None:
        bench.to_csv(RES / "benchmark_braatz_dpca.csv", index=False)
        summary["benchmark"] = "results/benchmark_braatz_dpca.csv"
    (RES / "model_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print("\n".join(md))


def fig_bar(agg, dets):
    fig, ax = plt.subplots(figsize=(10, 3.4))
    w = 0.8 / len(dets)
    x = np.arange(1, N_FAULTS + 1)
    for j, n in enumerate(dets):
        a_ = agg[agg.detector == n].sort_values("fault")
        ax.bar(x + (j - (len(dets) - 1) / 2) * w, 100 * a_.DR, w * 0.9, color=C_SERIES[j], label=n,
               edgecolor="white", linewidth=0.5)
    ax.axhline(100 * TARGET_FAR, color=C_INK2, ls="--", lw=1)
    ax.text(3, 100 * TARGET_FAR + 2, "1% FAR target", color=C_INK2,
            ha="center", fontsize=8)
    ax.set_xticks(x, [f"{i}" for i in x])
    ax.set_xlabel("Fault IDV")
    ax.set_ylabel("Detection rate (%)")
    ax.set_ylim(0, 105)
    ax.set_xlim(0.4, N_FAULTS + 0.6)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.13))
    ax.grid(axis="x", visible=False)
    fig.savefig(FIG / "detection_rate_by_fault.png")
    plt.close(fig)


def fig_delay(agg, dets):
    fig, ax = plt.subplots(figsize=(10, 3.2))
    x = np.arange(1, N_FAULTS + 1)
    for j, n in enumerate(dets):
        a_ = agg[agg.detector == n].sort_values("fault")
        ax.plot(x, a_.delay_min / 60.0, "o", ms=6, color=C_SERIES[j], label=n,
                markeredgecolor="white", markeredgewidth=1)
    ax.set_yscale("log")
    ax.set_xticks(x, [f"{i}" for i in x])
    ax.set_xlabel("Fault IDV (missing marker = not detected)")
    ax.set_ylabel("Detection delay (h, log)")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.savefig(FIG / "detection_delay_by_fault.png")
    plt.close(fig)


def fig_charts(store, dets, name):
    d = dets[name]
    for stat in ("T2", "Q"):
        fig, axes = plt.subplots(7, 3, figsize=(10, 13), sharex=True)
        for k, ax in enumerate(axes.flat):
            if k > N_FAULTS:
                ax.axis("off")
                continue
            t, s, _ = store[(name, k)]
            ax.semilogy(t, s[stat], color=C_SERIES[0], lw=0.8)
            ax.axhline(d.lim_[stat], color=C_INK, ls="--", lw=0.9)
            if k > 0:
                ax.axvline(ONSET_H, color=C_INK2, ls=":", lw=1)
            ax.set_title("Normal (no fault)" if k == 0 else f"IDV({k})", loc="left")
            ax.grid(axis="x", visible=False)
        for ax in axes[-1]:
            ax.set_xlabel("Time (h)")
        fig.suptitle(f"{name} {stat.replace('T2', 'Tآ²')} statistic, test replicate 1 "
                     f"(dashed = alarm limit, dotted = fault onset 8 h)",
                     x=0.01, ha="left", color=C_INK)
        fig.tight_layout()
        fig.savefig(FIG / f"{name}_{stat}_charts.png")
        plt.close(fig)


def benchmark_check():
    """DPCA (l=2) on the original Braatz/Russell data with *theoretical* 99%
    limits, as in Russell et al. (2000), for comparison with the literature."""
    if not (BENCH / "d00.dat").exists():
        return None
    Xtr = np.loadtxt(BENCH / "d00.dat")
    Xtr = Xtr.T if Xtr.shape[0] == 52 else Xtr
    rows = []
    for name, kw in (("PCA", dict(lags=0)), ("DPCA", dict(lags=2))):
        d = PCADetector(name=name, **kw).fit([Xtr])
        d.lim_ = d.lim_theory_
        for f in range(0, 22):
            X = np.loadtxt(BENCH / f"d{f:02d}_te.dat")
            a, _ = d.alarms(X)
            post = np.arange(len(X)) >= 160
            pre = ~post if f else np.ones(len(X), bool)
            rows.append(dict(detector=name, fault=f, n_pc=d.n_pc,
                             DR_T2=a["T2"][post].mean() if f else np.nan,
                             DR_Q=a["Q"][post].mean() if f else np.nan,
                             FAR_T2=a["T2"][pre].mean(), FAR_Q=a["Q"][pre].mean()))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
