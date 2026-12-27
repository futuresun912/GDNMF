# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a) · [V2 evidence](experiments/V2.md) · [Results](experiments/v2_comparison.csv) · [Paired comparisons](experiments/v2_pairs.csv) · [Trials](experiments/v2_trials.csv)

The MATLAB / Octave solvers optimize the two-sided square-activation objective in equations (7) and (10). **V2** adds a reusable, feature-only graph, a separate optional label-guided initialization and a decoder fitted conditionally on a shared starting embedding. These additions change the published procedure. The original random-start API and V1 experiments remain available.

## Quick start

From the repository root, use a nonnegative features-by-samples matrix `X`, the known number of classes `K` and only the observed class IDs in `1:K`. Divide the benchmark matrix by its positive global maximum.

```matlab
addpath experiments
test_gdnmf
test_v2
demo_gdnmf
```

```matlab
o = gdnmf_config(X,K);               % optional third argument for a benchmark preset
[H0,m0] = gdnmf_v2(X,[],[],K,o);    % no labels
[H,m] = gdnmf_v2(X,idx,y(idx),K,o); % idx is a vector of observed sample indices
[scores,details] = gdnmf_evaluate(H,y,K,10,123,idx);
mean(details.unlabeled,1)
```

For many masks on the same matrix, build `cache = gdnmf_graph(X,K,o)` once. Call `start = gdnmf_warm(cache,idx,y(idx),o)` for each mask, then `[H,m] = gdnmf_refine(X,start,idx,y(idx),K,o)`. Rebuild the cache when the data, their order, rank or graph options change. The one-call interface disables both label paths when alpha is zero. The lower-level functions deliberately allow separate controls. For large datasets, `gdnmf_fit(X,idx,y(idx),K,struct('init','prototype'))` avoids the neighbor graph and spectral solve.

## V2 results

Each cell shows ACC / NMI / micro purity, averaged over five seeds with ten k-means++ starts per seed. V2 uses the per-matrix presets in [gdnmf_config.m](gdnmf_config.m). The paper columns are from Table 2.

| Public matrix | Paper GDNMF | V2, 0% | Paper GD²NMF | V2, 10% |
|---|---|---|---|---|
| COIL20 | .6313 / .7481 / .6521 | .7675 / .9003 / .8212 | .7535 / .8173 / .6701 | .9856 / .9885 / .9861 |
| ARface | .4609 / .6955 / .4753 | .7102 / .8812 / .7494 | .4828 / .7178 / .4512 | .7598 / .8924 / .7834 |
| CMUPIE | .8225 / .9611 / .8967 | 1.0000 / 1.0000 / 1.0000 | .8585 / .9584 / .8367 | .9999 / .9998 / .9999 |
| Yale | .4485 / .4886 / .4667 | .5772 / .5916 / .5838 | .5091 / .5530 / .5091 | .5777 / .5930 / .5846 |
| Caltech101-20 | .4349 / .4460 / .6746 | .4809 / .5412 / .7113 | .4655 / .5215 / .6954 | .6118 / .5859 / .7483 |

**Interpretation.** All 30 means exceed both the printed method values and the best printed competitors in their supervision group. These are descriptive comparisons on public matrices. Data versions, label masks, metrics and initialization can differ from the paper. The graph initialization alone clears all 30 method targets. Training improves five of these scores, ties eight and reduces seventeen. On the same unlabeled columns, supervision improves ACC on COIL20, ARface and Caltech101-20 in every paired split. The structural comparisons show mixed results. See [V2 evidence](experiments/V2.md) for full controls and timings.

## Reproduce V2

Use Python with NumPy, pandas and SciPy for input preparation and aggregation. The fitting code uses MATLAB or GNU Octave without add-on toolboxes. Tests ran in GNU Octave 9.4.0. No licensed MATLAB runtime was tested.

```bash
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; run_v2('data','paired_runs')"
python3 experiments/v2_summary.py paired_runs --out reproduced
```

To check the archived results without downloading data, run `python3 experiments/v2_summary.py experiments/v2_trials.csv --out reproduced`. For a short run use `python3 experiments/prepare_data.py --only Y` and `paired_v2('Y','main','data','paired_runs')` after adding the experiments folder. The summary script requires the full design.

## Earlier solver and V1 archive

[Historical results](experiments/comparison.csv) · [V1 ablations and timings](experiments/FINDINGS.md) · [V1 trials](experiments/trials.csv)

For a nonnegative features-by-samples matrix `X`, a known number of classes `K`, and a vector of class IDs in `1:K`:

```matlab
[H0,m0] = gdnmf_fit(X,[],[],K);              % unsupervised
opts = struct('init','graph','alpha',10,'seed',17);
[H,m] = gdnmf_fit(X,idx,y(idx),K,opts);       % only observed labels
[scores,details] = gdnmf_evaluate(H,y,K,10,123,idx);
mean(details.unlabeled,1)                     % independent matching on the complement
```

`H` is the final feature matrix. `m.G1` is the reconstructed first layer. `m.history` stores total loss, reconstruction loss and weighted label loss, beginning immediately after pretraining. `m.params` contains the learned factors. `m.start` is the graph embedding **before** layerwise training when enabled. `m.steps` records accepted step sizes. Input scale affects the meaning of alpha. The benchmark divides each public matrix by its positive global maximum.

For the old evaluation signature use `[acc,nmi,purity]=GDNMF(X,Y,paras)` with full labels as a vector or one-hot matrix. It randomly samples the labeled fraction specified by `paras.label_ratio` (default zero). The legacy `lr` is superseded by adaptive step control and triggers a warning. Use the fit interface for data with genuinely missing labels.

### V1 main experiment

Each cell gives **ACC / NMI / purity**. Each result averages five fits and ten independent greedy k-means++ starts per fit, using the unmodified last-layer columns. No restart is selected by accuracy.

| Public matrix | Paper GDNMF | Enhanced, 0% labels | Paper GD²NMF | Enhanced, 10% labels |
|---|---|---|---|---|
| COIL20 | .6313 / .7481 / .6521 | .7423 / .8936 / .8027 | .7535 / .8173 / .6701 | .8224 / .9332 / .8649 |
| ARface | .4609 / .6955 / .4753 | .7013 / .8620 / .7363 | .4828 / .7178 / .4512 | .7024 / .8620 / .7345 |
| CMUPIE | .8225 / .9611 / .8967 | .9989 / .9998 / .9991 | .8585 / .9584 / .8367 | .9940 / .9989 / .9953 |
| Yale | .4485 / .4886 / .4667 | .5737 / .5877 / .5807 | .5091 / .5530 / .5091 | .5572 / .5842 / .5661 |
| Caltech101-20 | .4349 / .4460 / .6746 | .4804 / .5434 / .7094 | .4655 / .5215 / .6954 | .4921 / .5689 / .7304 |

All 30 enhanced means exceed the corresponding printed values for the two proposed methods. Several qualifications matter.

- **Attribution.** Clustering the warm start alone already exceeds all 30 targets. On COIL20 the full semi-supervised approach improves ACC from .8092 at initialization to .8224. On ARface the same comparison falls from .7511 to .7024. The mean objective decrease during fine-tuning is 29.55% across 50 main fits. Reconstruction and clustering quality are separate outcomes.
- **Supervision.** Semi-supervised ACC improves on COIL20, Caltech101-20 and slightly on ARface. It drops on Yale and CMUPIE. The full approach trails the best published semi-supervised COIL20 ACC (.8472). Architectural ablations and depth results are in [summary.csv](experiments/summary.csv). The data do not establish universal superiority of two layers, both branches or soft constraints.
- **Protocol.** Presets were developed on the same benchmark families, including exploratory clustering comparisons. These are descriptive transductive experiments. They do not estimate out-of-sample performance. All data appear in the reconstruction term. Only the randomly chosen ceiling of 10% of labels enters a supervised fit. Different initializations and the public data versions can change scores.
- **Metrics.** ACC uses maximum-weight one-to-one assignment. NMI uses the arithmetic entropy mean. Micro purity sums the largest class count per cluster and divides by sample count. This implies purity ≥ ACC. Some printed cells violate this bound. The original evaluation helper is missing, so comparisons to those numbers are numerical only.
- **Sanity check.** On a new random permutation of CMUPIE columns, the unsupervised fit reached 1.0000 ACC. Randomly permuting only the scoring labels reduced it to .0700, with identical cluster IDs. The highly separable initialization accounts for the near-perfect result.

### Reproduce V1

Use Python 3 with NumPy, SciPy and pandas for data preparation and aggregation. No original face or object matrices are redistributed. Check the source terms for your use. URLs, SHA-256 checksums, shape checks and extraction rules are in [prepare_data.py](experiments/prepare_data.py). Use `--cache DIR --offline` for a local raw-data cache. The public files match Table 1, including the 560-dimensional ARface release (two repeated pairs retained), CMUPIE pose 27 and the 928-dimensional Caltech LBP view. The exact input hashes and splits used by the authors are unavailable.

```bash
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; run_all('data','runs')"
python3 experiments/summarize.py runs
```

For a quick check, prepare only Yale with `--only Y` and call `run_suite('Y','main')` after adding the experiments directory. To recompute summary tables directly from the archived trials, run `python3 experiments/summarize.py experiments/trials.csv`. Files in `runs/` are generated outputs. The RNG streams for split, fit and clustering are 31000, 41000 and 51000 plus the 1-based seed. Standard deviations are computed across fit means, never by treating all restarts as independent training runs. The archived timing observations are machine and load dependent.

The main group uses seven multiplicative pretraining iterations per subproblem and up to ten fine-tuning steps. Controls use the same short budget, with random initialization or with the label diffusion disabled. The additional `long_control` experiment increases random-start budgets to 100 and 60 on one paired seed. Ablations use three matched splits. The depth sweep uses the supplement's decay .3 and alpha 100 with one split. The latent rank changes with depth, which affects these comparisons. In the one-sided ablations the other chain has one layer. Removing the nonlinear branch leaves a direct NMF with a soft label head. Removing the linear branch also removes its label head.

### V1 solver and cost

The deep branch is reconstructed on every accepted update, and all derivatives use the same parameter state. The direct gradients from the linear reconstruction and label head are added to the final feature gradient. The method uses square-root NMF targets, Gram products for pretraining, block-scaled nonnegative descent and backtracking. The W, U and V updates use damped multiplicative directions. Label operations work on a compact set of columns, eliminating the dense sample mask. Finite differences check 1,510 entries across seven configurations.

At fixed ranks and iteration counts the core solver scales linearly in sample count. The optional graph computes exact neighbors in blocks, requiring quadratic pair comparisons, plus a spectral solve. Its additional cost is included in the main fit times. The graph path is intended for moderate-size datasets. For large data use `init='random'` and raise the pretraining budget as needed.

The current gdnmf_fit default waits for three consecutive small improvements before stopping. The V1 presets set patience to one. Useful options include `max_L_left`, `max_L_right` (both 2), `decay_rate` (.3), `alpha` (1 with observations), `pre_iter` (12), `max_iter` (20), `precision` (single or double), `branch` (both, deep, shallow), `guidance` (zero disables label diffusion), `neighbors`, `geometry`, and `seed`. See [preset.m](experiments/preset.m) for fixed enhanced configurations.

For paired solver timing, check out the linked upstream revision and point `upstream` at its `GDNMF-GIT/func` directory. Run `time_one('Y','data',upstream,5,'runs/timeY.csv')` after adding the experiments directory. The temporary legacy copy supplies the missing projected step, limits both solvers to 8 updates per NMF and 5 fine-tuning steps, and disables early stopping. It preserves upstream indexing and stale-layer behavior. Both paths use double precision, random starts, the same shuffled inputs and depths of 2/2. One warm-up is discarded and trial order alternates. These times measure fitting kernels under equal update budgets, excluding clustering and the graph extension. They do not measure time to equal accuracy.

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
