# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## Quick start

V13 fits nonnegative random factors, then takes three safeguarded joint steps. Both the nonlinear basis and feature chains are trainable. K-means uses the final H alone. No spectral initialization is used. The model retains the shallow term, square activations, label mask and objectives of Eqs. (7) and (10). Pretraining and optimization differ from the released routines. For the paper-oriented settings see `gdnmf_paper_config()`.

From the repository root run `python3 experiments/prepare_data.py --only Y`. Columns of X are samples. The solver receives only the labels at J. One label-free cache can serve both fits on exactly the same X.

```matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 281;
rng(151000+seed,'twister')
order = randperm(size(X,2));
J = order(1:ceil(.1*size(X,2)));
o = gdnmf_v13_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
```

| Profile | Purpose |
| --- | --- |
| `gdnmf_v13_config(X,K)` | Three joint sweeps with the V13 arithmetic shortcuts |
| `gdnmf_v13_config(X,K,'plain')` | Disable the temporary reconstruction step in the similarity calculation |
| `gdnmf_v13_config(X,K,'direct')` | Same V13 algorithm with explicit V12 loss and softmax calculations |
| `gdnmf_v12_config(X,K,'code')` | Previous H-only similarity control with both chains trainable |
| `gdnmf_v12_config(X,K)` | V12 default with two similarity views where enabled |

[Previous V12 experiments](https://github.com/futuresun912/GDNMF/tree/709e960665ed5fdfbe817ef014d9fa05aef78ab5) · [V1–V11](HISTORY.md)

## Results on five public matrices

| Dataset | GDNMF ACC | NMI | Purity | GD²NMF ACC | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 0.6573 | 0.7742 | 0.6793 | 0.8497 | 0.8771 | 0.8613 |
| ARface | 0.6450 | 0.8294 | 0.6737 | 0.6920 | 0.8457 | 0.7144 |
| CMUPIE | 0.9555 | 0.9839 | 0.9615 | 0.9719 | 0.9905 | 0.9765 |
| Yale | 0.4968 | 0.5516 | 0.5115 | 0.5212 | 0.5718 | 0.5337 |
| Caltech101-20 | 0.4540 | 0.5221 | 0.7029 | 0.6309 | 0.5956 | 0.7742 |

Across six masks, 30/30 V13 means reached their respective GDNMF or GD²NMF values from Table 2. The per-mask count was 177/180 for V13 and 177/180 for V12. All three misses were on Yale, seed 285.

| Semi-supervised mean | V12 | V12 H-only | V13 |
| --- | ---: | ---: | ---: |
| ACC | 0.7282 | 0.7292 | 0.7331 |
| NMI | 0.7726 | 0.7723 | 0.7761 |
| Purity | 0.7703 | 0.7705 | 0.7720 |
| Unobserved ACC | 0.7157 | 0.7170 | 0.7211 |

**Attribution.** The reconstruction predictor operates on COIL20 and Caltech101-20. Relative to the V13 plain control, it changed mean ACC by +0.18 and +1.77 percentage points on these datasets. On the other three, the predictor is disabled. The default V12 comparison also changes the choice of similarity view.

**Two-sided learning.** With ordinary training the full model beat both single-side freezes on ACC in 14/30 trials. The mean ACC gain over freezing both was +2.37 percentage points. With equal accepted steps within each quartet, ACC beat both single-side freezes in 9/30 V13 trials and 10/30 V12 H-only trials. In the synchronized V13 studies, training loss was lower than both controls in 30/30 comparisons and hidden-entry RMSE in 30/30. The two shorter architectures were both beaten in 2/6 Figure 2 panels. The evidence for reconstruction is stronger than the evidence for clustering.

**Cost.** The median paired CPU ratio (V12 time divided by V13 time) was 1.149× over 60 complete fits, with 51 faster. Unsupervised and semi-supervised ratios were 1.127× and 1.164×. V13 direct divided by V13 was 1.117×. The largest relative difference in H between those last two implementations was 3.64e-06. Concurrent workloads affect timing. Results measure fixed training budgets, with no guarantee of equal final losses.

**Longer training.** Setting `o.max_iter=6` changed ordinary semi-supervised ACC from 0.7331 to 0.7287. In the synchronized comparison the joint fit beat both single-side freezes on ACC in 12/30 cases. The extension was run after the primary comparison. No best endpoint was selected for individual datasets.

**Restarts.** The optional `gdnmf_restarts(X,J,y(J),K,o,3)` selects a single fit by training loss alone. On 12 additional Yale masks the mean ACC changed from 0.5320 to 0.5255. One start remains the default.

The matrices match Table 1 in shape. The original files and splits could not be verified. The five datasets informed development, including exploratory checks on earlier seeds 241 and 242. The V13 settings were fixed before evaluating the new masks. These experiments assess repeatability on known datasets. Other algorithms were not retrained.

All clustering results average **all ten** k-means++ starts, then six masks with seeds 281–286. ACC uses optimal label matching. NMI uses arithmetic normalization. Purity is micro-averaged. The main scores include all samples. The `free_` columns rematch clusters on unobserved columns only. Direct classification head accuracy does not use matching. The last two measurements are both transductive.

## Solver changes

### Reconstruction feedback in the cosine calculation

Start from V12 with H-only similarity. Let R be the reconstruction derivative with respect to H through the current deep product and the shallow branch. It is already available by subtracting the observed supervised derivative from the full gradient. For each nonzero column h, project the matching column r onto the tangent plane to the sphere at h. This removes the radial term that has no first-order effect on cosine similarity.

```math
p_j=r_j-h_j\frac{h_j^\top r_j}{\max(\lVert h_j\rVert_2^2,\epsilon)},\qquad
Z=\left[H-\rho\frac{\lVert H\rVert_F}{\lVert P\rVert_F}P\right]_+ .
```

Here epsilon is the smallest normal positive value of the working precision. A negligible P leaves H unchanged. This temporary Z supplies the cosine weights for mixing **observed gradient columns**. It is never used for clustering, and it adds no target to the objective. Nonnegativity and descent are checked on the actual joint step. The decoder update gets its own descent check.

The predictor is an empirical option for the sharp uncentered kernel inherited from V12 (inverse temperature 150). The rule sets rho to the initial step, .25 on COIL20 and .20 on Caltech101-20. Centered kernels retain H with no prediction. The label weight, radii, initialization and three-sweep budget match V12. The unsupervised solver does not transfer gradients.

### Reducing repeated work

- Pretraining can recover an optimal projected ray's loss from the already computed scalar gain. The code rechecks close comparisons and cancellation cases. It skips the final Gram matrix when unnecessary.
- For a joint trial write D = AG − X. The squared residual is the sum of the squared norm of D and the inner product of W with W(HHᵀ) + 2DHᵀ. HALS reuses HHᵀ and −DHᵀ. Close decisions fall back to the full residual. The final accepted loss is evaluated explicitly.
- Bounded cosine logits permit a common shift before exponentiation and division after multiplication by the label gradient. Magnitude, sign and range guards fall back to the conventional column maximum. All observed references remain in use. The blocked kernel still has quadratic arithmetic at a fixed observed fraction.
- Synchronized ablations can retain four fitted states from the search for a common path. Each is reused only for its own freeze mask and exactly matching accepted steps. This saves repeated fits at the cost of extra memory. The one-output schedule call retains step vectors only.

## Reproduce V13

Use Python 3 with NumPy and SciPy for data preparation. Aggregation needs only the standard library. Tests used GNU Octave 9.4.0, Python 3.12 and single-thread OpenBLAS on Linux. MATLAB has not been tested. Use fresh result directories.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v13"
python3 experiments/test_v13_summary.py
octave-cli -qf --eval "addpath experiments; run_v13('data','v13')"
python3 experiments/v13_summary.py v13/runs --held v13/hidden --clocks v13/timing --extended v13/horizon --restarts v13/restarts --out v13/results
```

For a smoke test use `v13_suite('Y','data','smoke',281,'primary')`. The complete run can also be split by dataset. See `experiments/run_v13.m` for independent blocks.

| Reports | Interpretation |
| --- | --- |
| `table2.csv`, `fits.csv`, `pairs.csv` | Same-method paper targets, per-mask means and paired contrasts. Control and primary use the previous and current solvers respectively. The code and plain profiles share their own version's unsupervised fits |
| `factorial.csv`, `effects.csv` | Fixed left freezes F and L, fixed right freezes R. H, S and readouts still learn. The margin uses the stronger single-side control separately on each mask |
| `schedules.csv` | Ordinary versus synchronized accepted steps. The two versions each have their own common path. The sync12 control uses V12 with H-only similarity |
| `figure2.csv` | Shorter chains from the same pretraining. Changing depth can change width. The plotted flag selects the paper's six panels |
| `hidden.csv` | About 10% of input entries are hidden and filled from visible row means before configuration and training. The synchronized quartet is scored against the hidden values only |
| `timed_pairs.csv`, `timing.csv` | Six training orders after warm-up. Charge one pretraining and one fit per model. The unsupervised and supervised pair shares its pretraining clock. Exclude I/O, clustering and ablations. Relative errors compare V13 with its direct calculation |
| `restarts.csv` | Yale single versus three random starts. Seeds 281–286 are exploratory for this diagnostic. Seeds 301–312 are separate checks |
| `extended.csv`, `six_pairs.csv`, `six_effects.csv` | Additional six-sweep fits. Compare the ordinary full fit with three sweeps and run all four synchronized freezes. Each trajectory must reproduce its three-sweep prefix. Primary scores always use three sweeps |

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
