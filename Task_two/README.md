# TEP Plant-wide Decentralised Control — Ricker (1996) (SCE 520, Activity 2)

Reproduction of N. L. Ricker's decentralised plant-wide control structure for the
Tennessee Eastman process on the course simulator
[jkitchin/tennessee-eastman-profbraatz](https://github.com/jkitchin/tennessee-eastman-profbraatz),
and comparison with the simulator's built-in decentralised controller.

| Item | Where |
|---|---|
| Report section | `../REPORT.md` / `../REPORT.docx`, Part 2 |
| Ricker controller (19 loops + overrides) | `src/ricker_controller.py` |
| Scenario runner (setpoint changes, disturbances, D&V cost) | `src/simulate.py`, `src/run_scenarios.py` |
| Metrics and figures | `src/evaluate.py` |
| Control-structure diagram | `src/diagram.py` → `figures/ricker_control_structure.png` |
| Simulation results (CSV, 3-min samples) | `data/` (+ `metadata.json`) |
| Metric tables | `results/` |

## Reproduce

Same environment as Activity 1 (Python 3.12, `numpy scipy pandas matplotlib`,
plus the course simulator on the Python path — see `../Task_one/README.md`).

```bash
python src/diagram.py              # control-structure figure
python src/run_scenarios.py        # 29 runs x 48 h, ~30 min on 10 cores
python src/evaluate.py             # metrics + figures
```

`python src/simulate.py 10` runs a 10-h base-case check of the Ricker controller.

## Scenarios

All runs: 48 h, base case (Mode 1) start, change at t = 2 h.

* Ricker only — normal operation; production −15 %, +15 %, +40 % ("max");
  reactor pressure −60 kPa; %G −10 mol % (Downs & Vogel Table 7 / Ricker Figs 6–8).
* Ricker vs simulator built-in controller — IDV(1), (2), (4), (5), (6), (7), (8),
  (11), (13), (14), and IDV(12)+IDV(15) (the D&V recommended set is 1, 4, 8, 12+15).
