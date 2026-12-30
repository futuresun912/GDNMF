# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## Getting started

V17 keeps the two nonnegative chains, squared activations, shallow term and observed-label losses of Eqs. (7) and (10). It uses a different optimizer and initialization from the authors' routines. Only the final H is clustered. No spectral initialization or unobserved label is used in training.

Run `python3 experiments/prepare_data.py --only Y` from the repository root. The matrix X holds samples in columns. Supply only the labels at J.

~~~matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 701;
rng(151000+seed,'twister')
perm = randperm(size(X,2));
q = ceil(.1*size(X,2));
J = perm(1:q);
o = gdnmf_v17_config(X,K);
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

## What changes in V17

The first supervised update now lets the observed labels influence both deep chains.

1. Separate the exact label derivative from the reconstruction derivative. When at least two classes are observed, center the transported derivative across coordinates and observed columns. The exact derivative still governs the descent check.
2. Form a temporary nonnegative H. Re-evaluate the shallow and deep gradients there. Keep only blocks aligned with their gradients at the original point. Feed the tentative chain update back into the H direction when it passes the slope check. Neither proposal is scored or counted as a training step.
3. Backtrack on the original joint loss and check it again after fitting the readouts. The three accepted updates in the paired experiment have the same budget as V16. Unsupervised fitting is unchanged.

The residual filter holds its initial label-independent weights fixed for up to 4096 samples. A batch can reuse the initial unnormalized weights and store up to two dense n-by-n weight matrices. Larger local problems retain the blocked V16 filter. The code-based filter uses narrow products. The pretraining cache contains no label terms. No per-mask derivative, readout or later pilot is reused.

Use the optional third argument of `gdnmf_v17_config(X,K,profile)` for controlled comparisons.

| Profile | Behavior |
| --- | --- |
| `joint` (default) | H preview and feedback from the transformations |
| `control` | Keep centering and filter policy, skip the H preview |
| `oneway` | Preview H, omit first-sweep feedback to H |
| `raw` | Omit the new centering step |
| `refresh` | Recompute local weights for each proposal |

`gdnmf_v16_config` and `gdnmf_paper_config` remain available.

## Paired validation

We reran both versions on seeds 701–706 for each dataset. All features and the class count are available in this transductive setting. The semi-supervised fits observe 10% of the columns, rounded up. We average ten k-means++ starts per fit and weight the five datasets equally. Unlabeled ACC rematches clusters on the unobserved subset. The public matrices match Table 1 dimensions. The original hashes and splits are unavailable. These datasets informed development. Published competitors were not rerun.

| Solver | Unsupervised ACC | Semi ACC | Semi NMI | Semi purity | Unlabeled ACC | Table 2 means | Per seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V16 | 64.34% | 73.76% | 79.57% | 78.38% | 72.96% | 30/30 | 175/180 |
| V17 | 64.34% | 74.39% | 79.54% | 78.36% | 73.51% | 30/30 | 174/180 |

The last two columns compare with each method's own published mean. V17 missed five individual targets on Yale and one on Caltech101-20. Semi-supervised ACC improved over V16 on 20/30 pairs and exceeded unsupervised ACC on 27/30.

| Dataset | V16 ACC | V17 ACC | Change (pp) | V17 NMI | V17 purity | Unlabeled ACC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 87.05% | 87.60% | +0.552 | 90.46% | 88.58% | 86.80% |
| ARface | 71.48% | 71.59% | +0.104 | 86.14% | 74.06% | 70.29% |
| CMUPIE | 97.07% | 96.76% | -0.308 | 99.00% | 97.23% | 96.65% |
| Yale | 51.56% | 51.86% | +0.303 | 56.61% | 53.13% | 50.84% |
| Caltech101-20 | 61.64% | 64.13% | +2.488 | 65.48% | 78.83% | 62.97% |

Resampling paired seeds within each dataset 5,000 times gave 95% percentile intervals of [+0.092, +1.190] percentage points for ACC and [+0.055, +1.083] for unlabeled ACC. The intervals for NMI and purity include zero. Excluding Caltech101-20, the mean ACC change is +0.163 points. These intervals describe seed variability on the five fixed datasets.

### Does updating both sides help?

With the initial factors, label mask and three accepted step sizes held fixed within each quartet, we freeze F and L, R, or both. H, S and the readouts remain trainable. A win requires beating both single-side fits on that seed. The ACC margin compares to the better single side per seed. The Figure 2 comparison shortens a chain and counts wins in mean NMI and purity on Yale, COIL20 and CMUPIE.

| Solver | ACC wins | ACC margin (pp) | Loss reduction wins | Figure 2 |
| --- | ---: | ---: | ---: | ---: |
| V16 | 10/30 | −0.552 | 29/30 | 3/6 |
| V17 | 9/30 | −0.671 | 25/30 | 3/6 |

In a follow-up replay, all four V17 fits used the same k-means center **sample indices** chosen from the common initial code. This gave 10/30 ACC wins and a −0.157 point margin. The separate eight-way step check on Yale and COIL20 also showed no consistent advantage. The evidence supports improvements in training loss more often than in clustering.

Permuting the observed labels at the same first step changed F, L and S in 10/10 V17 probes and 0/10 V16 probes. This verifies the information path. Its independent benefit to clustering remains uncertain.

### Controls and efficiency

On seeds 721–722, `control` led `joint` in semi-supervised ACC (74.54% vs 73.75%). A follow-up with three fresh seeds per dataset rotated execution order. The speed ratio is the median paired V16 CPU time divided by profile CPU time, including pretraining and excluding evaluation.

| Seeds 741–743 | ACC | NMI | Purity | Unlabeled ACC | CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| v16 | 73.28% | 79.33% | 77.83% | 72.34% | 1.000× |
| control | 73.90% | 79.12% | 77.75% | 72.92% | 1.077× |
| joint | 74.37% | 79.19% | 77.77% | 73.36% | 0.990× |

The primary run's median CPU ratio was 0.673× under uneven concurrent load. The rotated comparison suggests similar costs for V16 and V17 joint. Batching three masks after pretraining matched all 30 separate V17 fits exactly. Median separate/batch ratios were 1.040× CPU and 1.003× elapsed. There is no consistent overall speedup. Benchmark locally before selecting a profile.

## Reproduce V17

Use fresh output directories. Tests ran on Linux with GNU Octave 9.4.0, single-threaded OpenBLAS and Python 3.12. MATLAB was not tested. Data preparation needs NumPy and SciPy. For a quick trial use `v17_suite('Y','data','smoke',701)`.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v17; test_evaluator; run_v17('data','trials')"
python3 experiments/v17_summary.py trials --out primary
python3 -m unittest discover -s experiments
~~~

Run all controls after the main experiment. The center replay reads its training paths from `trials/traces`.

~~~sh
octave-cli -qf --eval "addpath experiments; for d={'O','Y'}, v17_cross(d{1},'data','cross'); end"
octave-cli -qf --eval "addpath experiments; for d={'Y','O','C','P27','AR'}, id=d{1}; v17_controls(id,'data','parts'); v17_controls(id,'data','confirm',[],true); v17_probe(id,'data','probe'); v17_centers(id,'data','trials','centers'); end"
python3 experiments/v17_summary.py trials --components parts --cross cross --confirm confirm --probe probe --centers centers --out results
~~~

The summary validates individual starts, descent traces, common steps and label-free parity. Timings charge reused work to each row. Summing them overstates experiment time.

[Previous V16 methods and results](https://github.com/futuresun912/GDNMF/tree/7cd62e452fd8b4bba66a48a47375a6455da99ed0) · [Earlier versions](HISTORY.md)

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
