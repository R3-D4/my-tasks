"""Quick tuning checks (24 h runs) used while re-tuning the level loops."""
import sys
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def go(a):
    import ricker_controller as rc
    import simulate as s
    name, over, ev = a
    rc.RickerController.TUNING.update(over)
    d = s.run("ricker", ev, 24)
    x = d[d.time_h > 2]
    return (f"{name:24s} sd={d.attrs['shutdown_h']} "
            f"P[{x.XMEAS7.min():.0f},{x.XMEAS7.max():.0f}] "
            f"LR[{x.XMEAS8.min():.0f},{x.XMEAS8.max():.0f}] "
            f"LS[{x.XMEAS12.min():.0f},{x.XMEAS12.max():.0f}] "
            f"LST[{x.XMEAS15.min():.0f},{x.XMEAS15.max():.0f}] "
            f"prod[{x.XMEAS17.min():.1f},{x.XMEAS17.max():.1f}] end {x.XMEAS17.tail(40).mean():.2f} "
            f"G[{x.XMEAS40.min():.1f},{x.XMEAS40.max():.1f}] cost {x.cost.mean():.0f} "
            f"XMV4max {x.XMV4.max():.0f} XMV6mean {x.XMV6.mean():.0f}")


if __name__ == "__main__":
    ev6, ev13 = [(2, "idv", 6, 1)], [(2, "idv", 13, 1)]
    R = dict(k9=-2e-4, k10=-1e-3)
    X5 = dict(k9=-1e-3, k10=-5e-3)
    cases = [("IDV6 ricker-lvl", R, ev6), ("IDV6 x5-lvl", X5, ev6),
             ("IDV13 ricker-lvl", R, ev13), ("IDV13 x5-lvl", X5, ev13),
             ("normal x5-lvl", X5, []),
             ("prod-15 x5-lvl", X5, [(2, "sp", "prod", 19.507)])]
    with Pool(6) as p:
        for r in p.map(go, cases):
            print(r, flush=True)
