# Reproduce the V19 study

[Results](../docs/validation.md) · [Method](../docs/method.md) · [Tests](../tests/README.md)

Run from the repository root. We used GNU Octave 9.4.0 with single-threaded OpenBLAS and Python 3.12. Only data preparation requires NumPy and SciPy. Use a fresh output directory for each study. The MATLAB statements inside the quotes also work in an interactive session.

## One split on Yale

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 -m pip install numpy scipy
python3 experiments/prepare_data.py --only Y
octave-cli -qf --eval "setup_gdnmf; run_v19('data','runs/smoke',{'Y'},901)"
~~~

Inspect `runs/smoke/trials/Y_final_901.csv` and its step trace in `trials/traces`. The full audit below requires all five datasets.

## Five datasets

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "setup_gdnmf; run_v19"
python3 experiments/v19_summary.py runs/v19 --out runs/v19/results
~~~

The [converter](prepare_data.py) verifies each pinned source file with SHA-256 and scales the feature matrix by its maximum. Use `--offline` to reuse `data/raw`. Public releases match Table 1 dimensions. The exact files and splits used in 2023 are unknown.

| Block | Seeds | Fits per split |
| --- | --- | --- |
| `ref`, `fast`, `final` | 901–906 | V17, V18 fast and V19 semi-supervised, plus V19 unsupervised |
| `ablate` | 901–903 | Shorten either chain or shuffle the observed labels |
| `sync` | 901–903 | Train both sides, freeze each side separately or freeze both with matched steps |

[run_v19](run_v19.m) accepts optional dataset IDs, a row vector of seeds and a phase (`main`, `controls` or `all`). To resume, rerun the affected dataset and seed in the same directory. This replaces its output files. Use disjoint IDs for parallel jobs. Keep each phase in the same study directory.

The [audit](v19_summary.py) rejects incomplete studies, malformed scores, inconsistent initial losses, broken descent traces and mismatched freeze steps or center IDs. It writes eight CSVs.

- `table2` and `figure2` compare individual means with [paper targets](archive/paper.csv) and shortened architectures.
- `means`, `pairs`, `speed` and `freeze` report aggregated scores, paired differences, timing ratios and freeze controls.
- `fits` and `centers` contain one row per fit or shared-center evaluation. Raw logs retain all ten starts.

Scores are fractions. Multiply differences by 100 for percentage points. The independent unit is a split, including its initialization. The ten starts on one representation are averaged together.

## Previous study

For the full V18 protocol and historical results, see the [V18 reproduction guide](https://github.com/futuresun912/GDNMF/blob/f1980d9b1aae0bffaa628ed81da453864a516dec/experiments/README.md). The original commands remain available in this checkout.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "setup_gdnmf; run_v18('data','runs',true)"
python3 experiments/v18_summary.py runs/trials --centers runs/centers --components runs/parts --confirm runs/confirm --cross runs/cross --fast runs/fast --out runs/results
~~~

For the main study only, use `run_v18('data','runs',false)` and omit `--fast`, `--components`, `--confirm` and `--cross`. The MATLAB commands inside the quotes also run from an interactive session.
