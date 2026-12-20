"""
Ricker (1996) decentralised plant-wide control of the Tennessee Eastman process,
implemented as a controller plug-in for the course simulator
(jkitchin/tennessee-eastman-profbraatz).

Structure (Ricker 1996, Fig. 2 / Table 2):

  Production-rate index Fp (100 = 23.0 m3/h of stream 11). Every flow loop 1-7
  gets the setpoint y_sp,i = r_i * Fp  (ratio control, Eq. 1).

  Loop  CV                               MV
  ----  -------------------------------  ---------------------------------
   1    A feed  (XMEAS 1)                XMV 3   (flow, setpoint r1*Fp)
   2    D feed  (XMEAS 2)                XMV 1   (flow, setpoint r2*Fp)
   3    E feed  (XMEAS 3)                XMV 2   (flow, setpoint r3*Fp)
   4    A+C feed(XMEAS 4)                XMV 4   (flow, setpoint r4*Fp)
   5    Purge   (XMEAS 10)               XMV 6   (flow, setpoint r5*Fp)
   6    Sep. underflow (XMEAS 14)        XMV 7   (flow, setpoint r6*Fp)
   7    Stripper underflow (XMEAS 17)    XMV 8   (flow, setpoint r7*Fp)
   8    Production rate (XMEAS 17)       Fp trim (+/-10 units)
   9    Stripper level (XMEAS 15)        r7
  10    Separator level (XMEAS 12)       r6       (setpoint = stripper level)
  11    Reactor level (XMEAS 8)          separator-temperature setpoint (loop 17)
  12    Reactor pressure (XMEAS 7)       r5       (purge ratio)
  13    %G in product (XMEAS 40)         E_adj -> r2, r3 (Eqs. 5-6, + feedforward)
  14    yA  = 100*x23/(x23+x25)          r1
  15    yAC = x23 + x25                  r1 + r4  (Eqs. 9-10)
  16    Reactor temperature (XMEAS 9)    XMV 10  reactor coolant valve
  17    Separator temperature (XMEAS 11) XMV 11  condenser coolant valve
  18    Max reactor pressure (2950 kPa)  Fp override  (<= 0)
  19    Condenser valve at 95 % / 5 %    recycle valve XMV 5 override

  Fixed: XMV 9 (stripper steam valve), XMV 5 base (recycle valve set point),
         XMV 12 (agitator).

Feed-maximum logic (Eqs. 2-4), production ramp limit (30 % per 24 h) and %G
setpoint ramp limit (50 %G per 24 h) are included.

Units: ratios r_i are in engineering units per Fp unit (as in Ricker's paper,
e.g. r2 = 36.6 kg/h per Fp at the base case). PI controllers use the velocity
form, time in hours.
"""
from __future__ import annotations

import numpy as np
from tep.controller_base import BaseController

# 0-based indices
XM = dict(A=0, D=1, E=2, AC=3, P=6, LR=7, TR=8, PURGE=9, TS=10, LS=11,
          FSEP=13, LST=14, FPROD=16, STEAM=18, WCOMP=19,
          YA=22, YC=24, PURGE_COMP=28, PROD_D=36, G=39)
XV = dict(D=0, E=1, A=2, AC=3, RECY=4, PURGE=5, SEP=6, PROD=7, STEAM=8,
          RCW=9, CCW=10, AGIT=11)

# Ricker Table 3: feedforward ratios vs %G setpoint
FF_G = np.array([11.7, 53.7, 90.1])
FF_R2 = np.array([7.44, 36.58, 66.17])
FF_R3 = np.array([81.44, 44.34, 8.94])

FP_BASE_FLOW = 23.0   # m3/h of stream 11 that corresponds to Fp = 100


class PI:
    """Velocity-form PI: du = Kc*(e - e_old + dt/Ti*e). Output optional clamp."""

    def __init__(self, kc, ti_h, lo=-np.inf, hi=np.inf):
        self.kc, self.ti, self.lo, self.hi = kc, ti_h, lo, hi
        self.e_old = None

    def step(self, sp, y, u, dt_h):
        e = sp - y
        if self.e_old is None:
            self.e_old = e
        du = self.kc * ((e - self.e_old) + (dt_h / self.ti) * e if self.ti else 0.0)
        self.e_old = e
        return float(np.clip(u + du, self.lo, self.hi))


class RickerController(BaseController):
    name = "ricker1996"
    description = "Ricker (1996) decentralised plant-wide control"
    version = "1.0"
    controlled_mvs = list(range(1, 13))

    # tuning (see report for which values are Ricker's and which were re-tuned)
    TUNING = dict(
        flow_tau_s=20.0,                 # loops 1-7: integral flow control, ~20 s
        k8=2.0, ti8=400 / 60,            # production -> Fp trim       (Ricker)
        # Ricker's Kc (-2e-4, -1e-3) let the levels fall below the 30 % normal
        # limit under IDV 6/13 in this simulator; gains raised 5x, Ti kept.
        k9=-1e-3, ti9=200 / 60,          # stripper level -> r7        (5x Ricker)
        k10=-5e-3, ti10=200 / 60,        # separator level -> r6       (5x Ricker)
        k11=0.8, ti11=60 / 60,           # reactor level -> T_sep sp   (Ricker)
        k12=-1e-4, ti12=20 / 60,         # reactor pressure -> r5      (Ricker)
        k13=-0.4, ti13=100 / 60,         # %G -> E_adj [kmol/h]        (Ricker)
        k14=2e-4, ti14=60 / 60,          # yA -> r1                    (Ricker)
        k15=3e-4, ti15=120 / 60,         # yAC -> r1+r4                (Ricker)
        k16=-8.0, ti16=7.5 / 60,         # reactor T -> XMV10          (Ricker)
        k17=-4.0, ti17=15 / 60,          # separator T -> XMV11        (Ricker)
        k18=0.5, ti18=10 / 60,           # P > 2950 -> Fp override     (own)
        k19=1.0, ti19=30 / 60,           # cond. valve 95/5 % -> XMV5  (own)
    )

    def __init__(self, **overrides):
        self.tun = dict(self.TUNING, **overrides)
        self.reset()

    # ------------------------------------------------------------------ API
    def reset(self):
        self.ready = False
        self.sp = {}          # operator setpoints (targets)
        self.sp_eff = {}      # ramp-limited setpoints actually in use
        self.log = {}

    def set_target(self, name, value):
        """Operator setpoint change: 'prod' (m3/h), 'P' (kPa), 'LR' (%),
        'TR' (C), 'G' (mol %), 'yA', 'yAC' (%)."""
        self.sp[name] = float(value)

    # -------------------------------------------------------------- startup
    def _init(self, xmeas, xmv):
        t = self.tun
        y = xmeas
        self.Fp_sp = 100 * y[XM["FPROD"]] / FP_BASE_FLOW
        self.Fp_ramp = self.Fp_sp
        self.Fp_trim, self.Fp_or = 0.0, 0.0
        Fp = self.Fp_ramp
        flows = {1: y[XM["A"]], 2: y[XM["D"]], 3: y[XM["E"]], 4: y[XM["AC"]],
                 5: y[XM["PURGE"]], 6: y[XM["FSEP"]], 7: y[XM["FPROD"]]}
        self.r = {i: f / Fp for i, f in flows.items()}
        mv_of = {1: XV["A"], 2: XV["D"], 3: XV["E"], 4: XV["AC"],
                 5: XV["PURGE"], 6: XV["SEP"], 7: XV["PROD"]}
        self.mv_of = mv_of
        self.span = {i: 100 * flows[i] / max(xmv[mv_of[i]], 1e-6) for i in flows}
        self.ymax = dict(self.span)                       # Eq. 2 estimates
        self.u = xmv.copy()
        self.recy_sp = xmv[XV["RECY"]]
        self.u5hi = self.u5lo = 0.0

        ya = 100 * y[XM["YA"]] / (y[XM["YA"]] + y[XM["YC"]])
        yac = y[XM["YA"]] + y[XM["YC"]]
        base = dict(prod=y[XM["FPROD"]], P=y[XM["P"]], LR=y[XM["LR"]],
                    TR=y[XM["TR"]], G=y[XM["G"]], yA=ya, yAC=yac)
        for k, v in base.items():
            self.sp.setdefault(k, v)
            self.sp_eff[k] = v
        self.Ts_sp = y[XM["TS"]]

        # feedforward bias so that the switch-on is bumpless
        self.r2_bias = self.r[2] - np.interp(base["G"], FF_G, FF_R2)
        self.r3_bias = self.r[3] - np.interp(base["G"], FF_G, FF_R3)
        self.Eadj = 0.0

        self.pi = {k: PI(t[f"k{k}"], t[f"ti{k}"]) for k in
                   (8, 9, 10, 11, 12, 13, 14, 15, 16, 17)}
        self.pi[16].lo, self.pi[16].hi = 0, 100
        self.pi[17].lo, self.pi[17].hi = 0, 100
        self.pi[8].lo, self.pi[8].hi = -10, 10
        self.pi[18] = PI(t["k18"], t["ti18"], lo=-60, hi=0)
        self.pi["19hi"] = PI(t["k19"], t["ti19"], lo=-100, hi=0)
        self.pi["19lo"] = PI(t["k19"], t["ti19"], lo=0, hi=100)
        self.constrained = False
        self.ready = True

    # --------------------------------------------------------------- control
    def calculate(self, xmeas, xmv, step):
        if not self.ready:
            self._init(xmeas, xmv)
        y, u = xmeas, self.u
        dt = 1 / 3600                       # controller runs every 1 s step
        t = self.tun

        # ramp-limited operator targets
        def ramp(key, rate_per_h):
            d = self.sp[key] - self.sp_eff[key]
            self.sp_eff[key] += np.clip(d, -rate_per_h * dt, rate_per_h * dt)
        ramp("prod", 0.30 * FP_BASE_FLOW / 24)      # 30 % in 24 h
        ramp("G", 50 / 24)                          # 50 %G in 24 h
        for k in ("P", "LR", "TR", "yA", "yAC"):
            self.sp_eff[k] = self.sp[k]
        sp = self.sp_eff

        # ---- loop 8: production feedback trim on Fp (frozen if constrained)
        self.Fp_ramp = 100 * sp["prod"] / FP_BASE_FLOW
        if not self.constrained:
            self.Fp_trim = self.pi[8].step(sp["prod"], y[XM["FPROD"]], self.Fp_trim, dt)
        # ---- loop 18: high-pressure override (only acts above 2950 kPa)
        self.Fp_or = self.pi[18].step(2950.0, y[XM["P"]], self.Fp_or, dt)
        Fp = self.Fp_ramp + self.Fp_trim + self.Fp_or

        # ---- loop 13: %G (analyser every 0.25 h) -> E_adj, Eqs. 5-6
        if step % 900 == 0:
            self.Eadj = self.pi[13].step(sp["G"], y[XM["G"]], self.Eadj, 0.25)
        r2ff = np.interp(sp["G"], FF_G, FF_R2) + self.r2_bias
        r3ff = np.interp(sp["G"], FF_G, FF_R3) + self.r3_bias
        self.r[2] = r2ff - 32 * self.Eadj / Fp
        self.r[3] = r3ff + 46 * self.Eadj / Fp

        # ---- loops 14-15: reactor-feed A and A+C (analyser every 0.1 h)
        if step % 360 == 0:
            xa, xc = y[XM["YA"]], y[XM["YC"]]
            ya, yac = 100 * xa / (xa + xc), xa + xc
            r1_old = self.r[1]
            r1_new = max(1e-5, self.pi[14].step(sp["yA"], ya, self.r[1], 0.1))
            # anti-windup: do not raise r1 while the A-feed valve is saturated
            if not (u[XV["A"]] >= 99.5 and r1_new > r1_old):
                self.r[1] = r1_new
            dr1 = self.r[1] - r1_old
            s_old = self.r[1] + self.r[4] - dr1
            s_new = self.pi[15].step(sp["yAC"], yac, s_old, 0.1)
            self.r[4] = max(0.084, self.r[4] + (s_new - s_old) - dr1)

        # ---- loops 9-12: inventories
        self.r[7] = max(0.0, self.pi[9].step(50.0, y[XM["LST"]], self.r[7], dt))
        self.r[6] = max(0.0, self.pi[10].step(y[XM["LST"]], y[XM["LS"]], self.r[6], dt))
        self.Ts_sp = self.pi[11].step(sp["LR"], y[XM["LR"]], self.Ts_sp, dt)
        self.r[5] = max(0.0, self.pi[12].step(sp["P"], y[XM["P"]], self.r[5], dt))

        # ---- feed maximum logic, Eqs. 2-4 (feeds D, E, C). Stream 1 (A) is
        # excluded: on total loss of A (IDV 6) Eq. 3 would drive Fp to zero;
        # that case is handled by loops 14/15 and the pressure override 18.
        self.constrained = False
        for i in (2, 3, 4):
            ui = u[self.mv_of[i]]
            fi = y[[XM["A"], XM["D"], XM["E"], XM["AC"]][i - 1]]
            if ui > 50:
                self.ymax[i] = 100 * fi / ui
            fmax = 0.98 * self.ymax[i] / self.r[i]
            if fmax < Fp:
                Fp, self.constrained = fmax, True
        self.Fp = Fp

        # ---- loops 1-7: ratio/flow control (integral, tau ~ 20 s)
        meas = {1: XM["A"], 2: XM["D"], 3: XM["E"], 4: XM["AC"], 5: XM["PURGE"],
                6: XM["FSEP"], 7: XM["FPROD"]}
        alpha = 1.0 / t["flow_tau_s"]
        for i in range(1, 8):
            ysp = self.r[i] * Fp
            j = self.mv_of[i]
            u[j] = np.clip(u[j] + alpha * 100 * (ysp - y[meas[i]]) / self.span[i], 0, 100)

        # ---- loops 16-17: temperatures
        u[XV["RCW"]] = self.pi[16].step(sp["TR"], y[XM["TR"]], u[XV["RCW"]], dt)
        u[XV["CCW"]] = self.pi[17].step(self.Ts_sp, y[XM["TS"]], u[XV["CCW"]], dt)

        # ---- loop 19: recycle-valve override when condenser valve saturates
        self.u5hi = self.pi["19hi"].step(95.0, u[XV["CCW"]], self.u5hi, dt)
        self.u5lo = self.pi["19lo"].step(5.0, u[XV["CCW"]], self.u5lo, dt)
        u[XV["RECY"]] = np.clip(self.recy_sp + self.u5hi + self.u5lo, 0, 100)

        return u.copy()

    def get_parameters(self):
        return dict(Fp=getattr(self, "Fp", None), r=dict(getattr(self, "r", {})),
                    sp=dict(self.sp_eff), Ts_sp=getattr(self, "Ts_sp", None),
                    Eadj=getattr(self, "Eadj", None))
