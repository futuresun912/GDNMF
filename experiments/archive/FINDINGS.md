# Experimental evidence

The enhanced method clears the corresponding Table 2 numerical targets. Strong initialization explains most of this. Its scores exceed the cluster scores of the untrained graph initialization on only 5 of 30 cells. Please retain this control when comparing future solvers. The mean over five splits can conceal small changes in opposite directions.

## Matched ablations

ACC on the same three splits and ten clustering starts per fit. A basis-only fit keeps the feature chain at depth one, and vice versa. Depth changes also change hidden dimensions. All variants retain the same graph settings.

| Matrix | Full | Basis only | Feature only | Linear only | Deep only |
|---|---:|---:|---:|---:|---:|
| COIL20 | .8143 | .8211 | .8095 | .8066 | .8062 |
| CMUPIE | .9919 | .8873 | .9963 | .8862 | .9931 |
| Yale | .5572 | .5366 | .5578 | .5455 | .5590 |

The joint model beats the linear-only baseline in ACC on all three. It beats both the linear-only and deep-only versions on COIL20. The dual factorization does not consistently beat both one-sided versions. At decay .3 and alpha 100 the two-layer model has the highest ACC of depths 1–5 on COIL20 and CMUPIE, while one layer wins on Yale. This sweep uses one split. A matched hard-label baseline and a full rerun of all competing implementations are still missing.

The long random-start control uses one matched seed and 100 pretraining updates per layer plus up to 60 joint updates. Its unweighted ACC means for 0% and 10% labels, respectively, are .5655 and .5597 on COIL20, .3799 and .3836 on ARface, .6945 and .6996 on CMUPIE, .3873 and .4012 on Yale, and .3691 and .3985 on Caltech101-20. These results fall short of the Table 2 accuracy targets. They are a sensitivity check for this solver, not an exact rerun of the 2023 code.

## Paired timings

GNU Octave 9.4.0, OpenBLAS 0.3.29 with one BLAS thread, Intel Xeon Platinum 8573C. Each row is a ratio of medians for the same fixed update budget. Other work on the host and the small number of trials limit precision. No cross-hardware comparison to the paper's appendix is used.

| Matrix | Pairs | Patched upstream, s | Random-start core, s | Ratio |
|---|---:|---:|---:|---:|
| Yale | 5 | 0.621 | 0.348 | 1.79× |
| COIL20 | 3 | 5.056 | 2.098 | 2.41× |
| Caltech101-20 | 3 | 26.797 | 3.996 | 6.71× |
| ARface | 3 | 12.511 | 4.657 | 2.69× |
| CMUPIE | 3 | 15.600 | 4.619 | 3.38× |

The enhanced run's fit times include graph construction. They use different budgets and precision from the paired kernel benchmark. Speed to a common target remains unmeasured.

## Files

- [trials.csv](trials.csv) stores 146 fits × 10 restarts. The same fit timings are repeated on all ten rows. Use one row per fit for elapsed times. A blank start score means no graph initialization.
- [summary.csv](summary.csv) includes ablations, arithmetic means and sample SD across training seeds. A blank SD means just one fit.
- [comparison.csv](comparison.csv) joins the enhanced means to [paper.csv](paper.csv). The competitor columns are per-metric maxima of the published alternatives. Score deltas are absolute fractions.
- [long_trials.csv](long_trials.csv) contains the ten extra random-start fits. [order_test.csv](order_test.csv) contains the CMUPIE order check and the permuted-label null. [timings.csv](timings.csv) contains the raw paired benchmark.
- [run_all.m](run_all.m) and [summarize.py](summarize.py) regenerate the numerical study and its main tables. For the matched timing procedure see the repository README.
