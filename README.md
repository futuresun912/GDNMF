# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## Quick start

V14 fits nonnegative random factors, then takes three safeguarded joint steps. Both the nonlinear basis and feature chains are trainable. K-means uses the final H alone. No spectral initialization is used. The model retains the shallow term, square activations, label mask and objectives of Eqs. (7) and (10). Pretraining and optimization differ from the released routines. For the paper-oriented settings see `gdnmf_paper_config()`.

From the repository root run `python3 experiments/prepare_data.py --only Y`. Columns of X are samples. The solver receives only the labels at J. One label-free cache can serve both fits on exactly the same X.

```matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 321;
rng(151000+seed,'twister')
order = randperm(size(X,2));
J = order(1:ceil(.1*size(X,2)));
o = gdnmf_v14_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
```

Use `gdnmf_v14_config(X,K,'parallel')` to skip the first-sweep predictor. Both sides still train. The name describes how the trial is formed. It does not enable extra CPU threads.

| Profile | Purpose |
| --- | --- |
| `joint` (default) | Test the effect of updating the transforms before calculating the code direction |
| `parallel` | Same initialization and radii. Compute all block directions at one common iterate |
| `matched` | Apply V14 refinement to V13 pretraining |
| `lean` | Halve the pretraining sweep limits, rounding up, and retain three refinement sweeps |
| `contrast` | Optional fourth-root warm-up for tall matrices with root warm-up enabled. See Yale below |

[Previous V13 implementation and results](https://github.com/futuresun912/GDNMF/tree/f1ffc371bd7286567fc13c76de84daa9b5089e10) · [V12](https://github.com/futuresun912/GDNMF/tree/709e960665ed5fdfbe817ef014d9fa05aef78ab5) · [Earlier versions](HISTORY.md)

## Changes to the solver

**First-sweep prediction.** In the semi-supervised model, form a temporary nonnegative step on F, L, S and R while keeping H fixed. Honor the freeze mask. Backpropagate from that state to H, skipping the unused transform derivatives and their large residual product. This lets both transforms influence H on the first sweep even when the accepted step sizes are synchronized. Fall back to the old direction if the predicted loss is nonfinite or the direction fails the descent test at the original iterate. The pilot radius stays at the initial step even during replay. Only the subsequent backtracked joint trial can be accepted. The original loss must also pass a second check after readout updates. The pilot is an optimization heuristic and leaves the objective unchanged.

**Gradient balance.** For the sharp uncentered cosine regime inherited from V13, multiply the relative radii of S, F/L and R by 1.5 and increase the ratio of transferred to reconstruction direction norms from 10 to 18 before projection. The centered regime retains its prior settings. These choices are empirical. They depend on input statistics and are fixed across freeze masks. The supervised gradient uses observed labels only.

**Initialization.** When root warm-up is active on tall input, center the square-root features, apply a Gaussian random projection, subtract each projected column's minimum and rescale. This initializes the first coefficient matrix. A supplied seed takes priority and degenerate sketches fall back to random coefficients. For other root warm-ups, use three pretraining sweeps and keep the last right subproblem at four. The joint solver still fits the original X. A cache must use exactly the same data, order and intended initialization. Build a new cache when changing the pretraining profile.

## Results on five public matrices

The main comparison uses the same six seeds (321–326) across versions. We sample 10% of columns for labels, rounding up. Each representation is scored with the mean over all ten k-means++ runs. ACC uses optimal matching, NMI uses arithmetic normalization, and purity is micro-averaged. The main metrics cover all columns. The free scores rematch clusters on unlabeled columns only. Both measurements are transductive.

**Default V14 joint scores**

| Dataset | GDNMF ACC | NMI | Purity | GD²NMF ACC | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 0.6505 | 0.7715 | 0.6753 | 0.8490 | 0.8783 | 0.8615 |
| ARface | 0.6475 | 0.8290 | 0.6750 | 0.6969 | 0.8483 | 0.7196 |
| CMUPIE | 0.9514 | 0.9814 | 0.9564 | 0.9686 | 0.9895 | 0.9739 |
| Yale | 0.4906 | 0.5445 | 0.5049 | 0.5406 | 0.5787 | 0.5538 |
| Caltech101-20 | 0.4549 | 0.5207 | 0.6995 | 0.6171 | 0.6000 | 0.7791 |

**Profile comparison**. Percentages are dataset means with equal weights. Counts compare against the same methods in Table 2.

| Profile | Unsupervised ACC | Semi ACC | Semi NMI | Semi purity | Unlabeled ACC | Means | Per mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v13 | 63.97 | 73.26 | 77.72 | 77.49 | 72.08 | 30/30 | 177/180 |
| matched | 63.97 | 73.15 | 77.62 | 77.42 | 71.94 | 30/30 | 177/180 |
| joint | 63.90 | 73.44 | 77.90 | 77.76 | 72.19 | 30/30 | 179/180 |
| parallel | 63.90 | 73.46 | 77.94 | 77.75 | 72.21 | 30/30 | 180/180 |
| lean | 62.69 | 72.09 | 76.92 | 76.68 | 70.83 | 30/30 | 173/180 |

V14 joint missed Yale NMI at seed 325. Both joint and parallel exceeded the highest reported score among other methods in the same category on 27/30 means. The three remaining gaps were COIL20 unsupervised ACC and NMI and semi-supervised NMI. Competing algorithms were not retrained. The published files and masks could not be verified. The five public matrices match the dimensions of Table 1 and informed development. Additional seeds measure repeatability on these samples.

**Follow-up masks**. The parallel control reached 180/180 in the main comparison. This prompted a separate timing run, freeze study and a check on seeds 451–453. The following results exclude the original six masks.

| Profile | Unsupervised ACC | Semi ACC | Semi NMI | Semi purity | Means | Per mask |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| v13 | 64.13 | 73.03 | 77.58 | 77.16 | 30/30 | 89/90 |
| joint | 64.02 | 72.22 | 77.25 | 76.41 | 30/30 | 90/90 |
| parallel | 64.02 | 72.05 | 77.20 | 76.42 | 30/30 | 90/90 |

### What changes when both sides learn?

The last three columns are mean ACC differences in percentage points. The final column subtracts the better single side separately on each mask. This is a stricter comparison than using a single fixed baseline. Synchronized runs fix the accepted step sequence within each quartet. Each profile has its own sequence and the centered regime can adapt its mixing ratio to previous reconstruction progress.

| Profile and step rule | Beats both on ACC | Beats both on loss | Add left | Add right | vs better side |
| --- | ---: | ---: | ---: | ---: | ---: |
| V13 ordinary | 12/30 | 30/30 | +1.147 | +0.102 | -0.181 |
| Joint ordinary | 12/30 | 30/30 | +1.606 | +0.517 | +0.284 |
| Parallel ordinary | 17/30 | 30/30 | +2.093 | +1.049 | +0.614 |
| V13 synchronized | 7/30 | 30/30 | -0.024 | -0.077 | -0.438 |
| Joint synchronized | 11/30 | 27/30 | +0.031 | +0.116 | -0.301 |
| Parallel synchronized | 11/30 | 27/30 | +0.107 | +0.261 | -0.186 |

With synchronized steps, V14 joint had lower hidden-entry RMSE than either single-side fit in all 30 trials. The full architecture beat both shorter chains on 1/6 settings plotted in Figure 2. Shortening chains also affects widths and starts. These experiments support a reconstruction benefit and give mixed evidence for clustering.

### Training time and stability

The median paired CPU speed ratios relative to V13 were 0.968× for joint, 1.132× for lean and 1.065× for parallel. Joint was slower overall. Parallel was faster in 42/60 pairs in its separate alternating-order run. The three-profile comparison rotates all six orders after warm-up. Each standalone model is charged one pretraining and one refinement. The two objectives share a pretraining clock per profile and seed. Clustering, diagnostics and file I/O are excluded. Concurrent workloads affect timing. Training budgets and final losses vary.

On 40 additional Yale masks (341–380), semi-supervised ACC was 52.04% for V13, 52.14% with prediction only, 51.82% with the sketch alone and 51.98% with both. The sketch did not reliably improve stability. On a separate follow-up (401–440), fourth-root initialization with five pretraining sweeps gave 51.69% ACC with SD 2.10 points, compared to 52.22% with SD 2.73 for V13. At the same shorter budget with only square-root compression, ACC was 51.47% with SD 2.59. The alternative trades mean performance for lower observed variability.

## Reproduce V14

Use a fresh output directory. The reference runs used GNU Octave 9.4.0 and Python 3.12 on Linux with single-threaded OpenBLAS. MATLAB has not been tested. Data preparation needs NumPy and SciPy. Aggregation uses the Python standard library.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v14"
python3 experiments/test_v14_summary.py
octave-cli -qf --eval "addpath experiments; run_v14('data','v14')"
python3 experiments/v14_summary.py v14/runs --held v14/hidden --clocks v14/timing --parallel v14/parallel_timing --stability v14/stability --contrast v14/contrast --confirmation v14/confirmation --out v14/results
~~~

For a small smoke test after preparing Yale, run `v14_suite('Y','data','smoke',321,'primary')` with experiments on the path. Keep smoke results separate. Use the third argument of `run_v14` to split by dataset, e.g. `{'Y','O'}`. Aggregate after all five finish.

| Result files | Contents |
| --- | --- |
| `table2.csv`, `fits.csv`, `pairs.csv` | Same-method paper targets, all fits, differences and diagnostic costs |
| `factorial.csv`, `effects.csv`, `schedules.csv` | Ordinary and equal-step quartets for V13, V14 joint and parallel. A left freeze fixes F and L, a right freeze fixes R. H, S and readouts remain trainable |
| `figure2.csv` | Shortened architectures with the plotted flag marking the six NMI and purity comparisons |
| `hidden.csv` | Joint profile after hiding about 10% of entries and filling with visible row means. Scoring uses only hidden values |
| `replay.csv`, `timed_pairs.csv`, `timing.csv` | Three-profile timing and matched control. The latter reuses V13 pretraining and carries no standalone clock |
| `parallel_timing.csv` | Separate alternating-order V13 and parallel measurements |
| `stability.csv`, `contrast.csv` | Two additional Yale studies with disjoint seeds |
| `confirmation.csv`, `extra_table2.csv` | Separate follow-up on seeds 451–453 |

## Citation

```bibtex
@inproceedings{YangLiSun2023GDNMF,
  author    = {Zijian Yang and Zhiwei Li and Lu Sun},
  title     = {Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning},
  booktitle = {Proceedings of the Thirty-Second International Joint Conference on Artificial Intelligence},
  year      = {2023},
  pages     = {4486--4494},
  doi       = {10.24963/ijcai.2023/499}
}
```
