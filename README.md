# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## Getting started

V15 keeps the nonnegative two-sided factorization, squared activations, shallow term, observed-label mask and losses in Eqs. (7) and (10). It changes the optimization and initialization compared with the authors' routines. Both chains remain trainable. The solver uses no spectral initialization. Clustering uses the final H alone.

Run `python3 experiments/prepare_data.py --only Y` from the repository root. The matrix X holds samples in columns. Supply only the labels at J.

~~~matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 501;
rng(151000+seed,'twister')
perm = randperm(size(X,2));
q = ceil(.1*size(X,2));
J = perm(1:q);
o = gdnmf_v15_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
~~~

For another mask at the same pretraining seed, batch the fits. The first call below also requests an unsupervised model. The optional cache `a` requires identical X, column order, precision and pretraining settings. Omit it to pretrain once inside the batch.

~~~matlab
J2 = perm(q+1:2*q);
[Hs,models] = gdnmf_paper(X,{[],J,J2},{[],y(J),y(J2)},K,o,a);
assert(isequal(Hs{2},H))
~~~

The batch holds the initial transform products, reconstruction residual and its three large gradient products in memory. Each mask gets fresh U and V, its own supervised gradient and an independent line search. The cache is local to one call. Separate calls can use less peak memory. Use distinct pretraining seeds in separate calls when measuring initialization variability.

## Optimizer changes

1. **Step recovery.** A rejected supervised proposal tries up to four successive reductions by 0.8 before halving. The next sweep starts at least at the initial radius, within its configured cap. A scheduled replay still takes precedence. The joint objective must decrease or stay unchanged before and after the readout update.
2. **Residual similarity.** The kernel that mixes observed label gradients uses a second cosine logit. At each iterate, let E be the deep plus shallow reconstruction minus X and A the effective deep basis. The extra view is centered across samples. Its weight and definition depend only on pre-existing input regimes. Sparse inputs use A' E with weight 6, equal-energy inputs with contracted starts use E with weight 6, and the remaining inputs use the reconstruction gradient of H with weight 1 (2 for tall matrices). The sparse path reuses the product already computed in backpropagation. The view affects proposals only. No unobserved label enters fitting.
3. **Controls.** `gdnmf_v15_config(X,K,'restart')` uses step recovery alone. The `'metric'` option uses only the extra cosine. The default `'joint'` enables both. The experimental `'tangent'` option additionally projects transform directions. All four start from the V14 parallel factors. Unsupervised results are shared, since neither change applies without labels. `gdnmf_paper_config()` provides the earlier paper-oriented settings.

[Previous V14 code and validation](https://github.com/futuresun912/GDNMF/tree/ce83ec4e9d76384f865c5938f66014a91e7241c4) · [V13](https://github.com/futuresun912/GDNMF/tree/f1ffc371bd7286567fc13c76de84daa9b5089e10) · [History](HISTORY.md)

## Paired validation on five public matrices

Six seeds (501–506) per dataset, 10% of columns labeled with the count rounded up. We score every representation using the mean of ten k-means++ starts. ACC uses optimal matching, NMI uses arithmetic normalization, and purity is micro-averaged. Overall metrics include all columns. Unlabeled ACC separately rematches on the remaining columns. Both are transductive. Each dataset has equal weight.

| Solver | Unsupervised ACC | Semi ACC | Semi NMI | Semi purity | Unlabeled ACC | Means | Per seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V14 parallel | 63.99% | 72.85% | 77.55% | 77.08% | 71.53% | 30/30 | 177/180 |
| Recovery only | 63.99% | 73.05% | 77.66% | 77.28% | 71.71% | 30/30 | 177/180 |
| V15 joint | 63.99% | 73.31% | 77.77% | 77.37% | 72.07% | 30/30 | 178/180 |

The thresholds are the published Table 2 means for GDNMF and GD²NMF. These data have the Table 1 dimensions but exact original files and splits could not be verified. The five datasets informed development. This measures repeatability on known matrices. The six seeds were separate from the development trials. Other algorithms were not rerun.

| Dataset | GDNMF ACC | NMI | Purity | GD²NMF ACC | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 0.6563 | 0.7730 | 0.6788 | 0.8591 | 0.8863 | 0.8719 |
| ARface | 0.6496 | 0.8309 | 0.6771 | 0.7016 | 0.8491 | 0.7231 |
| CMUPIE | 0.9456 | 0.9796 | 0.9521 | 0.9597 | 0.9833 | 0.9639 |
| Yale | 0.4963 | 0.5512 | 0.5118 | 0.5228 | 0.5714 | 0.5360 |
| Caltech101-20 | 0.4517 | 0.5214 | 0.7001 | 0.6224 | 0.5986 | 0.7739 |

### Does two-sided learning help?

Each quartet starts with identical factors and uses a single accepted step sequence. Freezing the left side fixes F and L, freezing the right fixes R. H, S and readouts still train. A win requires beating both single-side controls on the same seed. Differences in ACC are percentage points. Each version chooses its own common sequence.

| Solver | ACC wins | Loss wins | Add left | Add right | vs stronger side | Figure 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V14 parallel | 15/30 | 27/30 | +0.334 | +0.212 | -0.100 | 2/6 |
| V15 joint | 9/30 | 27/30 | +0.082 | -0.054 | -0.515 | 0/6 |

Figure 2 instead shortens a chain. This also changes starting factors and may change width. The count uses the NMI and purity means on COIL20, Yale and CMUPIE. The following margins compare V15 with the higher of the two shortened-chain means in percentage points.

| Dataset | Metric | Full | Basis only | Feature only | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yale | NMI | 0.5714 | 0.5405 | 0.5727 | -0.136 |
| Yale | PURITY | 0.5360 | 0.5023 | 0.5389 | -0.293 |
| COIL20 | NMI | 0.8863 | 0.8825 | 0.8867 | -0.037 |
| COIL20 | PURITY | 0.8719 | 0.8656 | 0.8726 | -0.069 |
| CMUPIE | NMI | 0.9833 | 0.9338 | 0.9846 | -0.129 |
| CMUPIE | PURITY | 0.9639 | 0.8859 | 0.9665 | -0.254 |

### COIL20 stability and attribution

An additional 12 seeds (521–532) separate the effects of step recovery and the residual view. The SD is across seed-level means. All four configurations use the same start and labels for each seed.

| Variant | Semi ACC | SD (points) | Minimum | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: |
| V14 parallel | 84.51% | 2.96 | 77.93% | 87.70% | 85.61% |
| Recovery | 85.90% | 2.20 | 83.24% | 88.39% | 86.85% |
| Metric | 84.01% | 3.39 | 78.04% | 87.65% | 85.35% |
| V15 joint | 86.22% | 2.54 | 83.50% | 88.82% | 87.25% |

In a stricter follow-up on the six primary COIL20 seeds we fixed the steps across both versions and all four freeze masks, starting at 0.20 and shrinking to a common feasible path before scoring. ACC was 81.97% for V14 and 80.98% for V15. V15 beat both single-side variants on loss in 6/6 trials and on ACC in 1/6. Improved stability under the usual line search does not establish an independent clustering benefit of two-sided updates.

### Follow-up on the Figure 2 datasets

The main results motivated a separate test on seeds 551–556. The optional tangent profile removes the component of each transform gradient that only rescales basis columns or feature rows. It retains the original direction on a numerically degenerate block. Both versions use the same rule in their full and shortened architectures. This experiment was designed after the primary comparison. It covers only the three Figure 2 datasets and remains separate.

| Profile | Semi ACC | Semi NMI | Semi purity | Figure 2 | Synchronized ACC wins | vs stronger side (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| joint | 78.44% | 81.84% | 79.35% | 2/6 | 9/18 | -0.024 |
| tangent | 78.28% | 81.70% | 79.23% | 3/6 | 9/18 | -0.065 |

Both the primary study and the follow-up give mixed evidence for clustering. Use the ordinary joint profile for the five-matrix comparison. The tangent profile is experimental.

### Batch timing

We measured two groups of three label masks per dataset with a fixed initialization per group. All methods reuse pretraining. After warming all three methods, we measured them in forward and reverse order. V15 batch and individual V15 calls produced identical codes and model records in all 30 fits. Median paired training CPU speed was 1.144× relative to separate V15 calls and 1.059× relative to separate V14 parallel calls. Batch was faster than cached V15 in 7/10 groups. These ratios include one pretraining per group and exclude k-means and file I/O. Shared host load was variable. This result applies to batches, with no claim about single-fit acceleration.

## Reproduce V15

Use a fresh directory for all outputs. The reference environment used Linux, GNU Octave 9.4.0, single-threaded OpenBLAS and Python 3.12. MATLAB was not tested. Preparing public files requires NumPy and SciPy. Aggregation uses only the Python standard library.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v15"
python3 experiments/test_v15_summary.py
octave-cli -qf --eval "addpath experiments; run_v15('data','v15')"
python3 experiments/v15_summary.py v15/runs --stress v15/stress --cross v15/cross --clocks v15/clock --out v15/results
~~~

Test one dataset first with `v15_suite('Y','data','smoke',501,'v15')`. Keep that folder separate. To split work, use the third argument of `run_v15`, for example `{'Y','O'}`. Aggregate only after all five finish.

| Output | Contents |
| --- | --- |
| fits, table2, pairs | All fitted models, paper targets and paired differences including an unobserved-only rematch |
| figure2 | Two shortened architectures with the six published panel entries flagged |
| factorial, effects, schedules | Paired single-side and double freezes within each version, including shared steps |
| coil_fits, coil_stability | Twelve extra masks, four variants with the same pretraining and clustering starts |
| cross_fits, cross_effects | One common schedule across both versions and all four freeze patterns on COIL20 |
| geometry_fits, geometry_figure2, geometry_schedules, geometry_effects | Independent seed comparison of the joint and tangent profiles on the three Figure 2 datasets |
| timing | Two three-mask workloads per dataset, with the order reversed |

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
