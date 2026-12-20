"""
Draw Ricker's (1996) plant-wide control structure for the TEP
(figures/ricker_control_structure.png). Process lines solid, signals dashed.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon

FIG = Path(__file__).resolve().parents[1] / "figures"
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
UNIT_FILL = "#f2f2f2"

fig, ax = plt.subplots(figsize=(15, 9.5))
ax.set_xlim(0, 30)
ax.set_ylim(-0.6, 19.2)
ax.axis("off")


def unit(x, y, w, h, label):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.3",
                                fc=UNIT_FILL, ec=INK, lw=1.4))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=10,
            weight="bold", color=INK)


def line(pts, lw=1.6, color=INK, arrow=True):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="round", zorder=1)
    if arrow:
        ax.annotate("", xy=pts[-1], xytext=pts[-2],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=lw))


def sig(pts, color=INK2, label=None, lpos=None, fs=7.5):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=1.1, ls=(0, (4, 3)), zorder=2)
    ax.annotate("", xy=pts[-1], xytext=pts[-2],
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1))
    if label:
        lx, ly = lpos if lpos else pts[len(pts) // 2]
        ax.text(lx, ly, label, fontsize=fs, color=color, ha="center", va="center",
                bbox=dict(fc="white", ec="none", pad=0.6))


def valve(x, y, rot=0):
    s = 0.28
    if rot == 0:
        ax.add_patch(Polygon([[x - s, y - s], [x - s, y + s], [x + s, y - s], [x + s, y + s]],
                             closed=True, fc="white", ec=INK, lw=1.1, zorder=3))
    else:
        ax.add_patch(Polygon([[x - s, y - s], [x + s, y - s], [x - s, y + s], [x + s, y + s]],
                             closed=True, fc="white", ec=INK, lw=1.1, zorder=3))


def ctl(x, y, tag, num, color=BLUE):
    ax.add_patch(Circle((x, y), 0.62, fc="white", ec=color, lw=1.6, zorder=4))
    ax.text(x, y + 0.13, tag, ha="center", va="center", fontsize=7.5, weight="bold",
            color=INK, zorder=5)
    ax.text(x, y - 0.25, str(num), ha="center", va="center", fontsize=7, color=INK,
            zorder=5)


# ---------------------------------------------------------------- units
unit(8.5, 7.0, 3.2, 4.2, "Reactor")
unit(14.5, 13.0, 2.8, 1.4, "Condenser")
unit(19.5, 9.5, 3.0, 2.6, "Separator")
unit(19.5, 2.0, 2.6, 5.0, "Stripper")
ax.add_patch(Circle((21.0, 16.0), 0.8, fc=UNIT_FILL, ec=INK, lw=1.4))
ax.text(21.0, 16.0, "Comp.", ha="center", va="center", fontsize=8, weight="bold")

# ---------------------------------------------------------------- streams
# feeds A, D, E -> reactor
for y, name, s in ((12.2, "A feed (1)", 1), (10.6, "D feed (2)", 2), (9.0, "E feed (3)", 3)):
    line([(2.2, y), (7.8, y), (7.8, min(y, 10.9)), (8.5, min(y, 10.9))] if y > 11 else [(2.2, y), (8.5, y)])
    ax.text(0.2, y, name, va="center", fontsize=8.5, color=INK)
    valve(4.6, y)
# C feed -> stripper
line([(2.2, 3.0), (19.5, 3.0)])
ax.text(0.2, 3.0, "A+C feed (4)", va="center", fontsize=8.5)
valve(4.6, 3.0)
# reactor -> condenser -> separator (stream 7)
line([(10.1, 11.2), (10.1, 13.7), (14.5, 13.7)])
line([(17.3, 13.7), (21.0, 13.7), (21.0, 12.1)])
# separator vapour -> compressor -> recycle (stream 8) to reactor
line([(22.5, 11.4), (23.5, 11.4), (23.5, 16.0), (21.8, 16.0)])
line([(20.2, 16.0), (7.0, 16.0), (7.0, 8.0), (8.5, 8.0)])
ax.text(13.5, 16.35, "recycle (8)", fontsize=8, color=INK2, ha="center")
valve(22.2, 17.2, 1)
line([(21.0, 16.8), (21.0, 17.2), (23.5, 17.2), (23.5, 16.0)], lw=1.1, arrow=False)
ax.text(19.6, 17.2, "recycle valve XMV5", fontsize=7.5, color=INK2, ha="center")
# purge (stream 9)
line([(23.5, 16.0), (27.0, 16.0)])
valve(25.3, 16.0)
ax.text(27.2, 16.0, "Purge (9)", va="center", fontsize=8.5)
# separator liquid (stream 10) -> stripper
line([(21.0, 9.5), (21.0, 7.0)])
valve(21.0, 8.3, 1)
# stripper overhead (stream 5) -> reactor
line([(19.5, 6.0), (13.5, 6.0), (13.5, 8.6), (11.7, 8.6)])
ax.text(15.8, 6.35, "stripper overhead (5)", fontsize=8, color=INK2, ha="center")
# product (stream 11)
line([(20.8, 2.0), (20.8, 1.0), (27.6, 1.0)])
valve(23.4, 1.0)
ax.text(27.7, 1.0, "Product (11)", va="center", fontsize=8.5)
# coolant valves
valve(9.0, 6.2, 1)
ax.text(7.6, 6.0, "reactor CW\nXMV10", ha="center", fontsize=7.5, color=INK2)
line([(9.0, 6.5), (9.0, 7.0)], lw=1.0, arrow=False)
valve(15.9, 12.3, 1)
ax.text(15.9, 11.55, "cond. CW XMV11", ha="center", fontsize=7.5, color=INK2)
line([(15.9, 12.6), (15.9, 13.0)], lw=1.0, arrow=False)
valve(18.7, 2.3)
ax.text(16.6, 2.3, "steam XMV9\n(fixed)", ha="center", fontsize=7.5, color=INK2)

# ---------------------------------------------------------------- controllers
# production-rate index and ratio station
ax.add_patch(FancyBboxPatch((0.3, 13.6), 5.4, 3.6, boxstyle="round,pad=0.05",
                            fc="#eaf2fc", ec=BLUE, lw=1.4))
ax.text(3.0, 16.6, "Production index Fp", ha="center", fontsize=9, weight="bold")
ax.text(3.0, 15.7, "y_sp,i = r_i · Fp  (i = 1…7)", ha="center", fontsize=8.5)
ax.text(3.0, 14.9, "feed-max limit (Eqs. 2–4)", ha="center", fontsize=7.5, color=INK2)
ax.text(3.0, 14.3, "ramp ≤ 30 % / 24 h", ha="center", fontsize=7.5, color=INK2)

# flow controllers on feeds
for y, n in ((12.2, 1), (10.6, 2), (9.0, 3)):
    ctl(5.6, y + 0.72, "FC", n)
ctl(6.2, 3.8, "FC", 4)
ctl(25.3, 17.3, "FC", 5)
ctl(22.6, 8.3, "FC", 6)
ctl(23.4, 2.1, "FC", 7)
sig([(5.7, 13.75), (5.75, 13.45)], BLUE)
sig([(3.0, 13.6), (3.0, 4.5), (5.6, 4.0)], BLUE, "r4·Fp", (3.0, 6.5))

# inventory and quality loops
ctl(26.6, 2.6, "FC", 8, ORANGE)      # production
sig([(26.6, 1.0), (26.6, 2.0)], ORANGE)
sig([(26.6, 3.2), (26.6, 3.6), (28.6, 3.6), (28.6, 18.3), (3.0, 18.3), (3.0, 17.2)], ORANGE,
    "Fp trim (±10)", (15.0, 18.3))

ctl(17.6, 4.8, "LC", 9, ORANGE)      # stripper level
sig([(19.5, 4.8), (18.2, 4.8)], ORANGE)
sig([(17.6, 4.2), (17.6, 0.45), (22.4, 0.45), (22.9, 1.7)], ORANGE, "r7", (19.5, 0.45))

ctl(18.0, 10.8, "LC", 10, ORANGE)    # separator level
sig([(19.5, 10.8), (18.6, 10.8)], ORANGE)
sig([(18.0, 10.2), (18.0, 8.3), (22.0, 8.3)], ORANGE, "r6", (19.0, 8.0))
ax.text(16.6, 9.5, "sp = stripper\nlevel", fontsize=7, color=INK2, ha="center")

ctl(12.9, 10.6, "LC", 11, AQUA)      # reactor level
sig([(11.7, 10.6), (12.3, 10.6)], AQUA)
ctl(17.8, 12.3, "TC", 17, AQUA)      # separator temperature
sig([(13.5, 10.6), (17.3, 11.9)], AQUA, "T_sep sp", (15.3, 10.9))
sig([(17.2, 12.3), (16.2, 12.3)], AQUA)
sig([(19.5, 11.6), (18.3, 12.0)], AQUA)

ctl(9.4, 12.6, "PC", 12, ORANGE)     # reactor pressure
sig([(9.4, 11.2), (9.4, 12.0)], ORANGE)
sig([(9.4, 13.2), (9.4, 14.6), (25.3, 14.6), (25.3, 16.7)], ORANGE, "r5 (purge)", (17.5, 14.6))

ctl(11.0, 5.2, "TC", 16, AQUA)       # reactor temperature
sig([(11.0, 7.0), (11.0, 5.8)], AQUA)
sig([(10.4, 5.2), (9.0, 5.2), (9.0, 5.9)], AQUA)

ctl(25.0, 4.6, "AC", 13, YELLOW)     # %G product analyser
sig([(25.0, 1.0), (25.0, 4.0)], YELLOW)
sig([(25.0, 5.2), (25.0, 12.8), (5.7, 12.8), (5.2, 13.6)], YELLOW,
    "E_adj → r2, r3 (+ feedforward)", (15.0, 12.8))

ctl(4.4, 7.3, "AC", 14, YELLOW)      # yA
ctl(5.9, 6.0, "AC", 15, YELLOW)      # yAC
sig([(8.5, 7.5), (5.0, 7.3)], YELLOW, "reactor-feed\nanalyser", (7.0, 6.95))
sig([(8.5, 7.5), (6.5, 6.0)], YELLOW)
sig([(3.8, 7.3), (1.2, 7.3), (1.2, 13.6)], YELLOW, "r1", (1.2, 9.5))
sig([(5.3, 6.0), (2.0, 6.0), (2.0, 13.6)], YELLOW, "r1+r4", (2.0, 8.3))

# overrides
ax.text(6.2, 18.75, "Overrides: PC18 reactor P > 2950 kPa → reduce Fp;   "
        "19: condenser valve > 95 % or < 5 % → move recycle valve XMV5",
        fontsize=8, color=INK2, ha="left")

# legend
ax.plot([0.4, 1.4], [-0.1, -0.1], color=INK, lw=1.6)
ax.text(1.6, -0.1, "process stream", va="center", fontsize=8)
ax.plot([4.2, 5.2], [-0.1, -0.1], color=INK2, lw=1.1, ls=(0, (4, 3)))
ax.text(5.4, -0.1, "control signal", va="center", fontsize=8)
for k, (c, lab) in enumerate(((BLUE, "flow / ratio loops 1–7"), (ORANGE, "production & inventory 8–12"),
                              (AQUA, "temperature / level 11, 16, 17"), (YELLOW, "composition 13–15"))):
    ax.add_patch(Circle((9.0 + k * 5.2, -0.1), 0.25, fc="white", ec=c, lw=1.6))
    ax.text(9.4 + k * 5.2, -0.1, lab, va="center", fontsize=8)

ax.set_title("Ricker (1996) decentralised plant-wide control structure for the Tennessee Eastman process "
             "(loop numbers as in Ricker's Table 2)", loc="left", fontsize=10.5, color=INK)
FIG.mkdir(exist_ok=True)
fig.savefig(FIG / "ricker_control_structure.png", dpi=170, bbox_inches="tight")
print("saved")
