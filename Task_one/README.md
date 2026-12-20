# TEP Fault Detection — PCA / Dynamic PCA (SCE 520, Activity 1)

Unsupervised, generalised fault detection for the Tennessee Eastman Process (TEP)
using the course simulator
[jkitchin/tennessee-eastman-profbraatz](https://github.com/jkitchin/tennessee-eastman-profbraatz)
(closed loop, built-in decentralised controller). The detectors are trained on
normal data only and are never told which fault (if any) is active.

| Item | Where |
|---|---|
| Report section (methodology, results, discussion) | `../REPORT.md` / `../REPORT.docx`, Part 1 |
| Data generator | `src/generate_data.py` |
| Detectors (PCA, DPCA, moving-window DPCA, 3σ baseline) | `src/detectors.py` |
| Evaluation (DR, FAR, delay, figures, benchmark check) | `src/evaluate.py` |
| Generated datasets (CSV) + seeds / shutdown info | `data/`, `data/metadata.json` |
| Result tables | `results/` |
| Figures | `figures/` |
| Course Colab notebook used as reference | [`examples/introduction.ipynb`](https://github.com/jkitchin/tennessee-eastman-profbraatz/blob/master/examples/introduction.ipynb) in the simulator repository |

## Datasets (`data/`)

All runs: 48 h, 3-min sampling (960 samples), closed loop, distinct random seed per run.

| File | Use |
|---|---|
| `normal_train_r1..r3.csv` | fit the models (2 880 normal samples) |
| `normal_val_r1.csv` | set the alarm limits (independent normal run) |
| `normal_test_r1..r3.csv` | independent normal test runs (false alarms) |
| `faultXX_test_r1..r3.csv` | IDV(1)–IDV(20), fault switched on at t = 8 h (after sample 160) |

Columns: `time_h`, `fault_active` (ground truth, **not** given to the detector),
`XMEAS1..41`, `XMV1..12`. Runs that ended in a plant shutdown (IDV 6, 18, one IDV 12)
are shorter; see `metadata.json`.

## Reproduce

Tested on Windows 11, Python 3.12. No compiler needed.

```bash
# 1. environment
python -m venv .venv
.venv\Scripts\activate            # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# 2. simulator (course version). Either:
pip install git+https://github.com/jkitchin/tennessee-eastman-profbraatz
#    or, if pip cannot build it (no C compiler on Windows), download the repo zip,
#    extract it to external/tennessee-eastman-profbraatz-master and add its src/
#    folder to the path, e.g. create .venv/Lib/site-packages/tep_src.pth containing
#    the absolute path of external/tennessee-eastman-profbraatz-master/src

# 3. generate data (~50 min on 10 cores; --quick for a 1-min smoke test)
python src/generate_data.py

# 4. train, calibrate, evaluate, make figures (~1 min)
python src/evaluate.py
```

`evaluate.py` also runs the detectors on the original Braatz benchmark files
(`external/.../data/d00.dat`, `dXX_te.dat`) if the simulator repo is in `external/`,
as a check against Russell et al. (2000).

In Google Colab: upload this folder, run
`!pip install git+https://github.com/jkitchin/tennessee-eastman-profbraatz`, then steps 3–4.
Colab's Fortran backend is faster; results are statistically equivalent
but not bit-identical to the Python backend used here.

## Headline results (independent test data, 3 replicates per fault)

See `results/results_table.md` and `../REPORT.md` for the per-fault table.

* Normal test data: false-alarm rate 0.6–0.9 % (target 1 %).
* DPCA detects 17 of 20 faults; IDV(3), IDV(9), IDV(15) are not detectable
  (in line with the TEP literature).
* The moving-window variant raises detection of the hard random faults
  (IDV 10, 11, 16, 19, 20) considerably, at the cost of a few persistent
  false alarms.
* The course-notebook 3σ single-variable baseline detects far fewer faults
  and has twice the false-alarm rate.
