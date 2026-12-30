# Reproducing the paired study

Run from the repository root with an empty output directory. We used GNU Octave 9.4.0 with single-threaded OpenBLAS and Python 3.12. Only data conversion requires NumPy and SciPy.

## One dataset

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py --only Y
octave-cli -qf --eval "setup_gdnmf; v18_suite('Y','data','smoke/trials','smoke/centers',801)"
~~~

This smoke run checks both versions on one split. The main summary requires the complete five-dataset study.

## Full comparison

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "setup_gdnmf; run_v18('data','runs',true)"
python3 experiments/v18_summary.py runs/trials --centers runs/centers --components runs/parts --confirm runs/confirm --cross runs/cross --fast runs/fast --out runs/results
~~~

For the main study only, use `run_v18('data','runs',false)` and omit `--fast`, `--components`, `--confirm` and `--cross`. The MATLAB commands inside the quotes also run from an interactive session.

| Directory | Protocol |
| --- | --- |
| trials | Seeds 801–806, ordinary models, shortened architectures and four matched-step freezes per version |
| centers | Same fits with identical initial k-means sample IDs across versions and freezes |
| fast | Post hoc preview-only comparison on the same main splits |
| parts | Seeds 821–822, V17 and all three V18 profiles, reversed order on the second seed |
| confirm | Seeds 841–843, V17, fast and joint with rotated order |
| cross | All eight freezes on one common path for COIL20 and Yale |

Each fit observes 10% of samples rounded up for supervised runs. Unsupervised training sees no labels. Ten k-means++ starts are averaged within each fit. Starts on one fit are dependent. Metrics prefixed with `free_` rematch clusters on the unlabeled subset. All samples supply features during training. The number of clusters is known.

The summary checks individual starts, initial losses, accepted steps, descent, unlabelled parity and matched center IDs. The [reference scores](archive/paper.csv) and shared Python helpers are stored with the earlier studies. Use [validation](../docs/validation.md) for interpretation.
