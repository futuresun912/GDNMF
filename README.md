# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## Getting started

V16 keeps the two nonnegative chains, squared activations, shallow term and observed-label losses of Eqs. (7) and (10). It uses a different optimizer and initialization from the authors' routines. Only the final H is clustered. No spectral initialization or unobserved label is used in training.

Run `python3 experiments/prepare_data.py --only Y` from the repository root. The matrix X holds samples in columns. Supply only the labels at J.

~~~matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 601;
rng(151000+seed,'twister')
perm = randperm(size(X,2));
q = ceil(.1*size(X,2));
J = perm(1:q);
o = gdnmf_v16_config(X,K);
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

## How V16 changes the semi-supervised solver

* Scale the innermost F, L and R gradients by the inverse diagonal energy of the neighboring map with a ridge equal to its mean energy. Then use the original nonnegative projection and relative trust radii. Tied step sizes need not imply identical displacements after clipping.
* At the first sweep, tentatively move the transformations and S before computing the H proposal. Use the pilot only on positive alignment with the current H derivative. Joint backtracking checks the original loss before and after fitting the readouts. This pilot consumes no additional accepted step.
* Smooth the transported derivative D. For dense, non-tall inputs without the sharp transfer policy, Z holds centered, unit-normalized H columns. Compute (D Zᵀ) Z without a sample Gram matrix. In tall or sharp regimes, use local averages of D with weights proportional to exp(20 cosine) between centered reconstruction residuals, excluding the query itself. Use at most 4096 reference columns in blocks of 256 queries. Add the normalized correction at a relative weight of 1 for codes and 2 for residuals. These rules were developed on these public datasets and remain the same for every freeze mask and shortened chain. The unsupervised algorithm is unchanged.

Supply a third argument to `gdnmf_v16_config(X,K,profile)`.

| Profile | Change relative to V15 |
| --- | --- |
| `joint` (default) | Diagonal scaling, first-sweep prediction and smoothing |
| `chain` | Scaling and prediction |
| `filter` | Smoothing only |
| `parallel` | Scaling and smoothing without the predictor |
| `bounded` | Joint with at most 256 residual references |
| `stationary` | Joint with the first residual kernel held within each fit, at most 4096 samples for this kernel |

The last two options change only the local filter. Stationary mode stores an n-by-n weight matrix, uses fresh derivatives and resets the weights between fits. The default rebuilds its weights each sweep. `gdnmf_paper_config()` retains the earlier paper-oriented settings.

## Paired validation

These are the results of six paired seeds (601–606) on each of five public matrices. We label 10% of columns, rounded up, and average ten k-means++ starts for every fit. Dataset means have equal weight. All samples contribute features during fitting. Unlabeled ACC is rematched separately on unobserved columns. The study is transductive. The files match Table 1 dimensions, but original input hashes and splits are unavailable. The datasets informed development. Published baselines were not rerun.

| Solver | Unsupervised ACC | Semi ACC | NMI | Purity | Unlabeled ACC | Table 2 means | Per seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| V15 | 64.36% | 73.23% | 77.89% | 77.29% | 72.06% | 30/30 | 176/180 |
| V16 | 64.36% | 73.30% | 79.56% | 78.05% | 72.47% | 30/30 | 177/180 |

The last two columns compare to the corresponding GDNMF or GD²NMF mean in Table 2. Per-seed counts share the same inputs and are descriptive. The three V16 misses all arise on Yale seed 601. The paired 95% bootstrap interval in percentage points was [−0.365, +0.477] for ACC, [+1.411, +1.956] for NMI and [+0.539, +0.999] for purity. ACC changes varied across datasets, including a 1.748 point drop on Caltech101-20.

| Dataset | V15 ACC | V16 ACC | V16 NMI | V16 purity | Unlabeled ACC |
| --- | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 86.19% | 86.45% | 89.55% | 87.52% | 85.47% |
| ARface | 69.16% | 70.39% | 85.73% | 72.75% | 69.14% |
| CMUPIE | 96.13% | 96.45% | 98.97% | 97.06% | 96.31% |
| Yale | 51.56% | 51.85% | 57.14% | 53.12% | 51.20% |
| Caltech101-20 | 63.10% | 61.36% | 66.43% | 79.82% | 60.24% |

### Can clustering gains be attributed to both chains?

Freeze F and L, R, or both, with H, S and the readouts still trainable. Each quartet uses the same starting factors and the same three accepted step sizes. A win requires the full model to beat both single-side controls on the same seed. The margin averages paired differences to the stronger single side in percentage points. Each version chooses its own common path. A separate test also matches the path across both versions on Yale and COIL20.

| Solver | ACC wins | Loss wins | Margin | Add left | Add right | Figure 2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V15 | 10/30 | 29/30 | -0.594 | -0.007 | -0.206 | 1/6 |
| V16 | 10/30 | 29/30 | -0.521 | -0.271 | -0.042 | 2/6 |

Figure 2 shortens one chain. That can change the starting factors and feature width. The count uses the mean NMI and purity for Yale, COIL20 and CMUPIE. Optimization and clustering tell different stories. The evidence does not establish a consistent clustering advantage over both single sides.

| Dataset | Metric | V16 full | Basis only | Feature only | Margin (pp) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Yale | NMI | 0.5714 | 0.5463 | 0.5619 | +0.945 |
| Yale | PURITY | 0.5312 | 0.5033 | 0.5233 | +0.788 |
| COIL20 | NMI | 0.8955 | 0.8999 | 0.8967 | -0.443 |
| COIL20 | PURITY | 0.8752 | 0.8756 | 0.8781 | -0.297 |
| CMUPIE | NMI | 0.9897 | 0.9395 | 0.9905 | -0.079 |
| CMUPIE | PURITY | 0.9706 | 0.8919 | 0.9739 | -0.327 |

### Separate components and cost

The following ten fits per profile use seeds 621–622, separately from the primary comparison. Timing ratios are medians of paired training CPU times (V15 divided by the profile, including pretraining). Shared host load varied substantially.

| Profile | ACC | NMI | Purity | Unlabeled ACC | CPU ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| v15 | 72.73% | 77.39% | 76.96% | 71.62% | 1.000× |
| chain | 72.44% | 77.26% | 76.87% | 71.27% | 0.985× |
| filter | 73.02% | 78.82% | 77.51% | 72.26% | 0.904× |
| parallel | 73.14% | 78.92% | 77.57% | 72.39% | 0.803× |
| joint | 72.80% | 78.77% | 77.41% | 72.07% | 0.732× |

The median V15/V16 CPU time ratio was 0.993 in the primary comparison, before the exact first-trial product reuse was added. V16 reused 10/30 exact semi-supervised clustering results in the synchronized study. The paired runner also reuses the unrestricted fit when stopping rules permit. The first predicted left product is reused only for a trial at the identical radius. Neither experiment establishes a general speedup for individual fits.

The two local filter alternatives were timed against joint on COIL20 and Caltech101-20, reversing the order on seed 622. These four comparisons exclude pretraining and clustering. The smaller reference set and fixed weights are approximations. They do not replace main results.

| Alternative | CPU ratio | Wall ratio | Joint ACC | Alternative ACC |
| --- | ---: | ---: | ---: | ---: |
| bounded | 1.677× | 1.802× | 73.42% | 69.07% |
| stationary | 1.583× | 1.404× | 73.42% | 74.03% |

## Reproduce V16

Use fresh directories. The reference environment used GNU Octave 9.4.0, Linux, single-threaded OpenBLAS and Python 3.12. MATLAB was not tested. Only data preparation needs NumPy and SciPy. For a quick trial, use `v16_suite('Y','data','smoke',601)`.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v16; test_paired_reuse"
python3 experiments/test_v16_summary.py
octave-cli -qf --eval "addpath experiments; run_v16('data','runs')"
python3 experiments/v16_summary.py runs --out results
~~~

Run the additional controls and regenerate the extended tables.

~~~sh
octave-cli -qf --eval "addpath experiments; for d={'O','Y'}, v16_cross(d{1},'data','cross'); end"
octave-cli -qf --eval "addpath experiments; for d={'Y','O','P27','C','AR'}, v16_components(d{1},'data','parts'); end"
octave-cli -qf --eval "addpath experiments; for d={'O','C'}, v16_budget(d{1},'data','budget'); v16_budget(d{1},'data','stationary',621:622,'stationary'); end"
python3 experiments/v16_summary.py runs --components parts --cross cross --budget budget --stationary stationary --out extended
~~~

The summary validates individual starts, descent traces, common steps and label-free parity. The percentile intervals resample seed pairs within each of the five datasets. They do not measure uncertainty on new datasets. Raw timings in the paired runner charge reused work to each row, so do not sum them to estimate elapsed study time.

[Previous V15 methods, experiments and history](https://github.com/futuresun912/GDNMF/tree/0e2d7eceb221fad18e4167dc7c5e683e94913398) · [Earlier versions](HISTORY.md)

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
