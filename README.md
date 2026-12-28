# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## V11 · Joint steps and matched ablations

The V11 solver uses the two nonlinear chains and the shallow branch of the paper. It retains V10 nonnegative random initialization, squared activations, the losses in Eqs. (7) and (10), observed-label gradients, and the final H for clustering. Pretraining and optimization differ from the released algorithm. For the earlier paper-oriented settings see `gdnmf_paper_config()`.

### Quick start

Prepare Yale with `python3 experiments/prepare_data.py --only Y`. Columns are samples. Only the labels at the observed indices J enter semi-supervised training. Both variants below reuse a label-free cache.

```matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 221;
rng(151000+seed,'twister')
order = randperm(size(X,2));
J = order(1:ceil(.1*size(X,2)));
o = gdnmf_v11_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
```

For a two-sweep budget, use `gdnmf_v11_config(X,K,'short')` and the same seed. Every experiment uses the same initialization as the three-sweep solver for that seed.

### Results on the public datasets

| Dataset | GDNMF ACC | NMI | Purity | GD²NMF ACC | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 0.6611 | 0.7746 | 0.6831 | 0.8616 | 0.8871 | 0.8710 |
| ARface | 0.6491 | 0.8305 | 0.6761 | 0.6814 | 0.8493 | 0.7089 |
| CMUPIE | 0.9546 | 0.9835 | 0.9601 | 0.9602 | 0.9880 | 0.9666 |
| Yale | 0.4941 | 0.5472 | 0.5107 | 0.5233 | 0.5717 | 0.5359 |
| Caltech101-20 | 0.4565 | 0.5175 | 0.7008 | 0.6054 | 0.5926 | 0.7763 |

Over six random seeds, 30/30 mean scores reached the corresponding GDNMF or GD²NMF value in Table 2, versus 30/30 for V10 on these masks. The short profile reached 30/30. For the full V11 solver, the per-seed count was 177/180. These are point comparisons on public versions of the datasets. The experiment does not rerun competing methods.

The complete semi-supervised fit beat both matched one-side freeze controls on ACC in 12/30 trials and on training loss in 30/30. It exceeded both one-sided **depth** variants on mean ACC for 2/5 datasets. At equal accepted steps, the corresponding win counts were 7/30 for ACC and 30/30 for loss.

Across datasets, mean semi-supervised ACC rose from 0.7056 to 0.7264. The short solver achieved 0.6951. The unsupervised scores were unchanged. The full solver had lower hidden-entry RMSE than V10 on 30/30 masks and beat both single-side freezes on 27/30. These controls support a reconstruction benefit. The independent clustering advantage is inconsistent.

### How the solver works

The supervised solver normalizes each projected gradient relative to the current factor norm. The three entries in `o.radii` scale S, each left factor (F and L), and each right transform (R), relative to the H step. The following empirical rules were developed on these five datasets. The first applicable row wins. The V10 settings for initialization and supervision still apply.

| Input | Initial H step | Cap | S | F and L | R | Growth coefficient |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| More than 20% zeros | .25 | .25 | .05 | .12 | .16 | 0 |
| More features than samples | .10 | .10 | .20 | .20 | .20 | 0 |
| V9 row-scaled warm-up | .20 | .60 | .05 | .10 | .14 | 20 |
| Remaining inputs | .05 | .20 | .15 | .30 | .30 | 35 |

- **Feedback from reconstruction.** Measure the fractional drop g in reconstruction loss after a joint trial, before refitting readouts. With growth coefficient c, the next proposed step is min(cap, accepted step × (1 + c × max(0,g))). The full masked loss must still pass backtracking, followed by a separate readout descent check. A reconstruction increase is possible when supervision improves. The solver records `m.encoder_rec_gain` and `m.steps`.
- **Tall inputs.** For the second row, remove from the reconstruction proposal for each row of H the component parallel to that row. This limits changes in row energy to first order before mixing in the supervised direction and projecting. The final code is never normalized for evaluation.
- **Efficiency.** For dense inputs with at least as many samples as features, reuse cross-products and Gram matrices for initial residual checks. Recompute direct residuals near cancellation or a close decision. Reuse unchanged halves of the label prediction between U and V updates. The unsupervised path keeps the V10 update rule. Floating-point differences across BLAS builds may affect the trajectory.

### Interpreting the controls

| Block | Study |
| --- | --- |
| control | V10 on identical splits, including all four freeze settings, two shorter chains and the unsupervised model |
| joint | V11, raw and adjusted starting representations, unsupervised and shuffled-label controls |
| factor | Replicate the full fit, freeze one side or both, then shorten each chain separately |
| uniform | Give all transformations and S the same relative radius, matching the sum of squared radii of the two-layer joint proposal before projection |
| sync | Impose an identical sequence of accepted steps across the four freeze settings |
| short | Stop after two sweeps, with exact prefix checks in the summary |

All four freeze settings train S, H and the readouts. Freezing the left side fixes F and L. Freezing the right fixes R. Shortening a chain changes the architecture and can also change the code width. A strict win over both single-side controls requires two positive paired differences. In the synchronized diagnostic the full fit proposes a schedule. Every variant can shorten a step through the original backtracking rule. Replay the minimum accepted sequence until all variants agree. The extra diagnostic fits are excluded from solver timing. The same procedure on row-mean-imputed matrices uses only the imputed input and observed labels to choose steps. Hidden entries are reserved for scoring.

### Reproduce V11

Use Python 3 with NumPy and SciPy for data preparation and the standard library for aggregation. A smoke test is `v11_suite('Y','data','smoke',221,'joint')`. The two versions share evaluation and diagnostic helpers. The last argument 11 in the commands selects V11.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v10; test_v11"
python3 experiments/test_v11_summary.py
octave-cli -qf --eval "addpath experiments; run_v11('data','v11_runs')"
octave-cli -qf --eval "addpath experiments; for d={'Y','O','AR','C','P27'}, v10_holdout(d{1},'data','held',221:226,'joint',11); v10_holdout(d{1},'data','held10',221:226,'control',11); v10_holdout(d{1},'data','held_sync',221:226,'sync',11); v10_timing(d{1},'data','timing',221:226,11); end"
octave-cli -qf --eval "addpath experiments; v10_structure('data','structure',221:226,11)"
python3 experiments/v11_summary.py v11_runs --held held --control-held held10 --sync-held held_sync --structure structure --timing timing --out v11_results
```

Table 2 scores average every k-means++ start and then every seed. The training mask uses the first ceiling of 10% of a random permutation. Labels outside that mask are used for scoring. The CMUPIE subsets use class identities for dataset construction. `free_acc` rematches clusters on the remaining columns and `head_acc` measures direct classification there. The tests are transductive. The published inputs and masks cannot be verified exactly. These data were used in development, and new random seeds measure repeatability on the same samples. CPU measurements alternate versions after warm-up, include one pretraining per standalone fit, and exclude loading and clustering. GNU Octave 9.4.0 with single-thread OpenBLAS was used for validation. MATLAB remains untested.

## V10 · Random initialization and joint decoder refinement

Use `gdnmf_v10_config(X,K)` for the experimental solver. It preserves the two factor chains, square activation, reconstruction and masked supervision in Eqs. (7) and (10). It changes the starting factors, search directions, steps and decoder update. For the paper-oriented optimization path use `gdnmf_paper_config()`. All earlier profiles remain available.

### Quick start

Run `python3 experiments/prepare_data.py --only Y` first. X is a nonnegative feature-by-sample matrix. Supply the known class count and only the labels of the observed columns. The same label-free pretraining cache can be used for either objective.

```matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 201;
rng(151000+seed,'twister')
order = randperm(size(X,2));
J = order(1:ceil(.1*size(X,2)));
o = gdnmf_v10_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
```

### What changes

- **Initialization.** Start from V9 random nonnegative factors. No sample graph or eigensolver initializes H. The V9 row-scaled warm-up branch additionally contracts normalized initial codes toward their mean. For centered input column lengths r and normalized centered columns D, compute q as the column norms of DᵀD via the feature covariance. Standardize √(r/q) across columns to z. Scale the centered unit code by exp(clip(0.5z − 0.5, −1.5, 0)), restore its mean and multiply by the mean original norm. This heuristic acts once before readout calibration. Zero code columns stay zero.
- **Supervised trials.** When more than 20% of X is zero or the row-scaled branch applies, set alpha to 100. For each current unit code, weight the centered supervised gradients of observed columns by softmax of 100 times their cosine similarity. Compute blocks of at most 256 query columns. The weights require O(256q) working memory for q observed examples. This step uses sample similarities during fitting. It adds no graph penalty or new training labels. The proposed supervised component has ten times the norm of the adjusted reconstruction component. Initial and maximum relative steps are 0.20 for sparse inputs and 0.25 for the row-scaled branch. Transformation and S radii are one tenth as large. Other inputs keep the V9 supervised direction and alpha 10. Without labels the code uses the ordinary gradient and starts at 0.01.
- **Readouts and computation.** Each accepted encoder trial is followed by one cyclic nonnegative least-squares sweep (HALS) for W and four multiplicative sweeps for the label readouts. The decoder reuses the cached deep residual. For at least as many samples as features, solve the damped coefficient problem in column layout and reuse initial forward products during calibration. Floating-point orders may differ. Keep both descent checks and the three-sweep refinement budget. Only H goes to clustering.
- **Limits.** These empirical rules were developed on the five public matrices. Additional random seeds probe stability on the same samples. The original input files and masks could not be verified byte-for-byte. GNU Octave 9.4.0 was tested with single-threaded OpenBLAS. MATLAB output may differ.

### Validation

| Dataset | GDNMF ACC | NMI | Purity | GD²NMF ACC | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 0.6579 | 0.7737 | 0.6784 | 0.8309 | 0.8758 | 0.8459 |
| ARface | 0.6444 | 0.8276 | 0.6725 | 0.6678 | 0.8420 | 0.6960 |
| CMUPIE | 0.9541 | 0.9845 | 0.9602 | 0.9645 | 0.9901 | 0.9705 |
| Yale | 0.4939 | 0.5454 | 0.5080 | 0.5100 | 0.5623 | 0.5243 |
| Caltech101-20 | 0.4546 | 0.5266 | 0.7032 | 0.5424 | 0.5812 | 0.7693 |

Over six random seeds, 30/30 mean scores reached the corresponding GDNMF or GD²NMF value in Table 2, versus 26/30 for V9 on these masks. The per-seed count was 175/180. These are point comparisons on public versions of the datasets. The experiment does not rerun competing methods.

The complete semi-supervised fit beat both matched one-side freeze controls on ACC in 10/30 trials and on training loss in 28/30. It exceeded both one-sided **depth** variants on mean ACC for 2/5 datasets. This is mixed evidence for a separate advantage from training both sides.

| Block | Controlled comparison |
| --- | --- |
| control | Unmodified V9 |
| previous | V9 refinement with V10 start and alpha, including all four freeze settings |
| joint | Full fit, raw and transformed starts, unsupervised fit, permuted observed labels |
| factor | Repeat the full fit, freeze F and L or R or both, and shorten each chain separately |
| mu | Replace HALS for W with V9 multiplicative updates |
| local | Confine the centered supervised derivative to observed columns |

All freeze controls continue to fit H, S and readouts. Shorter chains can change the representation width or initial loss. `factorial.csv` separates both conditional gains and their interaction. An interaction alone does not establish superiority to both individual sides. The sensitivity tests change alpha or contraction separately. The CMUPIE study uses nested random subsets of 20–60 classes in steps of ten and all 68 classes. Across depths 1–5 the final width changes as well. For the extra masked-entry experiment, choose settings on the mean-filled matrix and score the hidden entries of the preprocessed input. These are transductive tests.

### Reproduce V10

Use NumPy and SciPy for data preparation. The summary uses the Python standard library. A short smoke test is `v10_suite('Y','data','smoke',201,'joint')`. Run the complete study from a clean output directory with the commands below.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v9; test_v10"
python3 experiments/test_v10_summary.py
octave-cli -qf --eval "addpath experiments; run_v10('data','v10_runs')"
octave-cli -qf --eval "addpath experiments; for key={'Y','O','P27','C','AR'}, v10_holdout(key{1},'data','held'); v10_holdout(key{1},'data','held9',201:206,'control'); v10_timing(key{1},'data','timing'); end"
octave-cli -qf --eval "addpath experiments; v10_structure('data','structure'); v10_sensitivity('O','data','sensitivity'); v10_sensitivity('C','data','sensitivity')"
python3 experiments/v10_summary.py v10_runs --held held --control-held held9 --timing timing --structure structure --sensitivity sensitivity --out v10_results
```

Seeds 201–206 share the label masks, model initialization seeds and ten k-means++ starts across controls. The label set is the first ceiling of 10% of a random permutation. Scores average all starts and then all seeds, without a best-run selection. ACC, arithmetic NMI and purity use all samples. `free_acc` rematches clusters on unobserved columns and `head_acc` scores class predictions directly there. Timing alternates the two versions after warm-up and includes one pretraining per standalone fit. It excludes input preparation and clustering.

## V9 · Balanced refinement without spectral initialization

Start with `gdnmf_v9_config(X,K)`. This experimental solver keeps the two nonlinear chains, square activation, observed-label mask and objectives (7) and (10). It uses a different optimizer and initialization schedule from the paper. It does not build a graph, perform an eigendecomposition, append class scores to the representation or need a dataset name. Earlier solvers remain available.

### Train on observed labels

Use a nonnegative feature-by-sample matrix. For the Yale example, run `python3 experiments/prepare_data.py --only Y` from the repository root first. Supply the known class count K. Labels outside J enter only the evaluation.

```matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 181;
rng(151000+seed,'twister')
order = randperm(size(X,2));
J = order(1:ceil(.1*size(X,2)));
o = gdnmf_v9_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
start = gdnmf_evaluate(m.init,y,K,10,171000+seed,J,96)
```

### Changes to training

- **Starting factors.** V9 retains random nonnegative factors, the identity bridge and the V8 default for ordinary inputs. For more features than samples it uses decay 0.7, damping 1 and eight pretraining sweeps per active subproblem. For other inputs with a square-root warm-up and column energies whose coefficient of variation is at most 1%, it divides each warm-up row by its standard deviation floored at 0.01 and uses damping 0.3. This scaling only initializes the first linear subproblem. Refinement always fits the original X. These are empirical choices developed on the public benchmarks. The `matched` profile leaves V8 pretraining intact.
- **Code gradient.** Separate the derivative of H into reconstruction and observed-label contributions. Suppress 98% of the common per-column reconstruction component. Center the supervised derivative across coordinates. With C the row-centered, column-normalized current H, propose a shared coordinate update by multiplying this supervised derivative on the right by I + CᵀC. The implementation uses only the observed columns in the first product and never allocates an n-by-n matrix. Scale the resulting term to five times the norm of the adjusted reconstruction direction. This is a trial direction, not a new loss term. Fall back to the ordinary gradient if the feasible direction fails the descent check.
- **Step selection.** In the supervised run, the relative step radius of each active transformation and S is half that of H. The initial step is 0.05. Without labels the standard direction and 0.01 initial step apply. Three joint sweeps replace the four V8 sweeps. The label weight remains 10. Refine W twice and U and V four times using multiplicative updates on their own subproblems. Both the projected trial and the following readout updates must pass the original objective check. `m.gradient_stats` reports raw reconstruction and supervised gradient norms for H and a fallback flag per accepted iteration.
- **Optional decoder.** For reconstruction, call `[W,info] = gdnmf_polish_decoder(X,m)` on the same input and use `W` in place of `m.params.W`. The default is two nonnegative coordinate sweeps using cached cross-products. An increase in reconstruction loss discards the proposal. The function leaves m, H and both class readouts unchanged. The primary clustering and masking experiments omit this step. The extra masked decoder comparison applies it to both versions on identical starts.

### Separate pretraining, joint refinement and supervision

Use the same random index, column order, cache and label subset for paired comparisons. The first four settings form a crossed experiment. The fifth repeats the V9 fit and changes which transformations can update.

| Block | Pretraining | Refinement | Additional comparisons |
| --- | --- | --- | --- |
| control | V8 | V8 | Unsupervised and semi-supervised |
| matched | V8 | V9 | Freeze each side or both, permute observed labels |
| previous | V9 | V8 | Freeze each side or both |
| joint | V9 | V9 | Raw and equalized starting codes, permuted labels |
| factor | V9 | V9 | Freeze each side or both, change one depth at a time |

The frozen groups always train H, S and the readouts. `fixed_left` freezes F and L, `fixed_right` freezes R, and `fixed_both` freezes all three. The depth controls can differ in initial loss and code dimension. A positive factorial interaction alone does not imply a higher ACC than each one-sided control. The 10% hidden-entry experiment fits row-mean-imputed matrices and measures transductive recovery on the masked positions of the preprocessed input. It cannot establish generalization to new examples.

### Repeat the V9 experiments

Use NumPy and SciPy for data preparation. The summary only requires the Python standard library. Each dataset can run in its own Octave process. For a quick check use `v9_suite('Y','data','v9_runs',181,'joint')`. The full summary checks all five datasets, all five blocks and ten k-means++ starts per representation.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v8; test_v9"
python3 experiments/test_v9_summary.py
octave-cli -qf --eval "addpath experiments; run_v9('data','v9_runs')"
octave-cli -qf --eval "addpath experiments; for key={'Y','O','P27','C','AR'}, v9_holdout(key{1},'data','hidden9',181:186,'joint','mask9'); v9_holdout(key{1},'data','hidden8',181:186,'previous','mask8'); v9_decoder(key{1},'data','decoder9'); v9_timing(key{1},'data','timing9'); end"
python3 experiments/v9_summary.py v9_runs --held hidden9 --previous-held hidden8 --decoder decoder9 --timing timing9 --mask-decoder mask9 mask8 --out v9_results
```

The study uses indices 181 through 186. The V8 seed offsets below are unchanged. Table 2 comparisons average all ten clustering starts before averaging splits. `head_acc` measures direct prediction on unlabeled columns without rematching. `head_macro` averages recall over classes represented there, `majority` uses the most frequent observed class and `coverage` is the fraction of unlabeled examples whose class appears in training. The clustering metric `free_acc` separately matches clusters on unlabeled columns. Scores and contrasts use 0–1 units. The separate timing test warms up both solvers, alternates their order and uses the same V9 cache for both. It excludes pretraining and clustering. Decoder timings add the extra measured CPU cost to the main run for an estimate. Repeated runs on the same public matrices are dependent.

## V8 · Random-start training and two-sided ablations

Use `gdnmf_v8_config(X,K)` to train from random factors without an external embedding, a sample graph, an eigendecomposition or a dataset ID. This is an experimental solver for the same two-sided architecture and objectives (7) and (10). The V7 spectral profile and the earlier solver remain available separately. Keep their results separate when comparing to Table 2.

### Fit and score

Prepare Yale with `python3 experiments/prepare_data.py --only Y` (NumPy and SciPy), or supply a nonnegative feature-by-sample matrix and a known cluster count. Only observed labels are supplied during semi-supervised training.

```matlab
addpath experiments
load data/Y.mat
K = max(y);
rng(151161,'twister')
p = randperm(size(X,2));
J = p(1:ceil(.1*numel(p)));
o = gdnmf_v8_config(X,K);
o.seed = 161161;
a = gdnmf_pretrain(X,o);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171161,J,96)
before = gdnmf_evaluate(m.init,y,K,10,171161,J,96)
```

### Optimization choices

- **Random initialization.** The same two-layer width rule as V7 depends on matrix dimensions and K. The square middle subproblem uses the exact initialization S = I and G₁ = B. All nontrivial subproblems start with random factors. The learned sample codes are scored directly.
- **Damped least squares.** Given a fixed dictionary, solve the small normal equations with a diagonal shift proportional to the mean Gram diagonal. Project the proposal to the nonnegative orthant, then minimize the unpenalized row residual along each projected ray. Normalize dictionary columns before solving for coefficients. Reject a sweep if it increases the subproblem loss. The shift is confined to the proposal. The final objective has no new penalty. This changes the optimization algorithm relative to the published multiplicative updates.
- **Input scaling.** The default profile uses four warm-up sweeps on the elementwise square root of X and one multiplicative sweep on X for the first linear factorization. Its two losses are recorded separately. With more than 20% exact zeros, use X throughout and damping 3 instead of 0.1. This empirical choice and the iteration limits were developed using the five public benchmarks. Both nonlinear subproblems have four sweeps. The `raw` profile skips the warm-up and uses four damped sweeps on X for every dataset.
- **Refinement.** Before fitting the readouts, equalize the nonzero column norms of the initial code to their mean. This affects the starting state. The model then fits the original X, using four common-gradient projected sweeps, backtracking and up to two readout sweeps per accepted step. The supervised weight is 10. The `split` profile starts like `raw` and gives the transformations a separate line search, followed by a fresh gradient for H and S. It records both intermediate losses and step histories. The extra pass costs time and may lead to a different local solution.

### Measure both chains independently

`experiments/v8_suite.m` clones a common pretrained state and checks the initial objective in the four training modes. F and L parameterize the basis side, R the feature transformation. S, H and the readouts stay trainable in every mode.

| Model | Update F and L | Update R |
| --- | --- | --- |
| semi | Yes | Yes |
| fixed_left | No | Yes |
| fixed_right | Yes | No |
| fixed_both | No | No |

For a score where larger is better, the interaction is full minus right-only minus left-only plus neither. The two conditional effects compare the full model to each single update. A positive interaction by itself does not imply that the full model beats both. In `factorial.csv`, loss reduction is defined as one minus final loss divided by the common starting loss.

The natural depth controls `feature` and `basis` implement the two one-sided architectures using pretrained prefixes. They can have different starting losses and `basis` has a wider clustering code. `collapsed` instead starts with the equivalent effective first basis, preserving the initial loss. `deep` and `shallow` remove one prediction and reconstruction branch. The reset diagnostic restores the pretrained transformations in an already fitted model without changing its final code. It measures conditional dependence of the loss only.

### Reproduce V8

Run from the repository root. Set the BLAS thread count before starting Octave. The hidden-entry experiment is a separate diagnostic and does not enter the clustering summary.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_paper; test_v6; test_v7; test_v8"
python3 experiments/test_v8_summary.py
octave-cli -qf --eval "addpath experiments; run_v8('data','v8_runs')"
octave-cli -qf --eval "addpath experiments; for key={'Y','O','P27','C','AR'}, v8_holdout(key{1},'data','v8_holdout'); end"
python3 experiments/v8_summary.py v8_runs --held v8_holdout --out v8_results
```

For one trial use `v8_suite('Y','data','v8_runs',161,'joint')`. For one dataset use `run_v8('data','v8_runs',{'Y'})`. The summary expects these blocks on all five datasets.

| Block | Seed indices | Purpose |
| --- | --- | --- |
| joint | 161–166 | V8 default, code before and after initial scaling, unsupervised and semi-supervised fits, permuted observed labels |
| factor | 161–166 | Full replay, both freeze flags, one-sided depths, collapsed basis and single branches |
| control | 161–166 | V7 random momentum with 40 sweeps per nontrivial subproblem and no graph |
| raw | 161–163 | Direct damped pretraining without input compression |
| main | 141–146 | Development experiment with raw input and separate line searches |
| paired, coupled | 141–143 | Split structural controls and the four common-gradient controls on the same starting states |
| sensitivity | 141–143 | Remove initial code balancing, remove both balancing and split steps, or double the coupled refinement budget |
| cold, graph | 141–143 | V7 random momentum and V7 spectral references on the development splits |

The 10% label masks, pretraining factors, k-means++ draws and label permutations use offsets 151000, 161000, 171000 and 181000 plus the seed index. Average all ten clustering starts per code before averaging seeds. The `free_*` metrics rematch clusters on the unlabeled columns. `head_acc` is a direct label prediction on those columns. `v8_holdout` independently masks each feature entry with probability 0.1 (offset 191000), fills it with the observed row mean, then compares reconstructions against the hidden values. This measures transductive recovery on partially observed examples. It does not test new samples. Timing fields for shared caches repeat across models. Compare the cost of one pretraining plus one fit, and count graph construction separately when applicable.

## V7 · Early initialization and controlled comparisons

The V7 profile keeps the two nonlinear chains, the squared activations, the objectives in Eqs. (7) and (10), and clustering on the trained last-layer code. It changes initialization and the optimization budget. The optional graph is a strong source of clustering information. Always compare the final code with the graph code alone and with random starts before attributing improvements to learning.

### Fit one model

Prepare the public data with `python3 experiments/prepare_data.py --only Y` (NumPy and SciPy). Use a nonnegative matrix with one sample per column and a known cluster count K.

```matlab
addpath experiments
load data/Y.mat
K = max(y);
rng(151121,'twister')
p = randperm(size(X,2));
J = p(1:ceil(.1*numel(p)));
o = gdnmf_v7_config(X,K);
o.seed = 161121;
[a,P] = gdnmf_start(X,K,o,'early');
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171121,J,96)
initial_scores = gdnmf_evaluate(P,y,K,10,171121,J,96)
```

- **Early start.** The same rule for all datasets uses up to 4K principal coordinates, partial whitening (exponent 0.20 on covariance eigenvalues) and a locally scaled neighborhood graph. It retains component-wise stationary vectors before the eigensolve on the remaining subspace. If the number of components exceeds the available width, a deterministic seeded projection compresses the stationary space. The graph uses all feature columns and K. It receives no labels or dataset identifier. Graph construction still needs quadratic work in the number of samples.
- **First and last factors.** Initialize only the first linear coefficient matrix B from squared entries of P. Row replication with inverse multiplicities preserves distances up to scale after taking the square root. The final right NMF starts randomly. The square intermediate factorization starts at the exact solution `S = I`, `G1 = B`. Refinement updates S. Reuse P only with the same data, column order and initializer settings, via `gdnmf_start(X,K,o,'early',P)`.
- **Budgets.** The V6 width rule selects the smallest decay in 0.3 to 0.7 (step 0.1) whose two-layer output has at least K rows. Pretraining caps are 4, 0, 4 and 24 MU sweeps. V6 fast uses four blocks of 8. The costs of these blocks differ. V7 retains the fast profile's four projected sweeps, two readout sweeps per accepted step and supervised weight 10. Compact mode frees old residuals during backtracking and accumulates large single-precision squared norms in double chunks.
- **Other starts.** Use `gdnmf_start(X,K,o,'late')` to seed only the final right factor, or `gdnmf_start(X,K,o,'random')` to omit the graph. For the separate random-start momentum comparison, set `o.pre_iter=40; o.right_iter=40; o.momentum=.8;` before constructing the cache. Extrapolated MU retries a regular update on a loss increase. Rejected trials cost extra work. Zero momentum uses ordinary MU. `gdnmf_paper_config()` retains the earlier paper settings.

### Reproduce V7 from the repository root

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_paper; test_v6; test_compact; test_v7; test_evaluator; check_compact; audit_components"
octave-cli -qf --eval "addpath experiments; run_v7('data','v7_runs')"
python3 experiments/v7_summary.py v7_runs --out v7_results
```

Use `v7_suite('Y','data','v7_runs',121,'release')` for one case. The summary expects every block below. It validates budgets, shapes, scores, objective accounting and pairing, and writes per-fit means, Table 2 comparisons, paired differences and independent replay checks.

| Block | Seeds | Comparison |
| --- | --- | --- |
| release | 121–126 | Fixed V7, graph alone, first and last pretrained layers, unsupervised, semi-supervised and permuted observed labels |
| reference, matched | 121–123 | V6 fast at fixed decay 0.3 with dataset-specific seeds, and V7 structural controls |
| plain40, inertial40, cold | 81–83 | Graph-free starts with plain or safeguarded momentum MU, and structural controls using momentum |
| main, confirm | 81–83, 101–103 | Earlier 0.25 whitening experiment and additional masks |
| late, random, structure | 81–83 | Last-factor, graph-free and structural comparisons for main |
| final, v6, ablate | 111–116, 111–113, 111–113 | Earlier 0.30 experiment, V6 reference and structural comparisons |
| repair, fix25 | 111–113, 81–83 | Repeat final and main with explicit component handling on COIL20 and CMUPIE |

Only `release` is the current profile. The two earlier whitening experiments deliberately replay the uncorrected eigensolver and should stay separate. Their structural controls cover Yale, COIL20 and CMUPIE. Both `matched` and `cold` cover all five datasets. Settings were developed on these benchmarks. New seeds test sensitivity to randomness on the same matrices.

For structural comparisons, `fixed_left` freezes F and L, `fixed_right` freezes R, and `fixed_both` freezes both sets. H, S and readouts can still change. `collapsed` replaces the nonlinear basis chain by its current effective first-layer matrix. These four controls check equal initial losses. `feature` and `basis` keep one deep chain using the original pretrained prefix. The latter changes the clustering dimension. `shallow` and `deep` keep one reconstruction and prediction branch. Different parameterizations can have different starting losses and compute costs.

The first ceiling of 10% of a random permutation supplies observed labels. Only the semi-supervised solver sees those labels. Clustering scores average all ten k-means++ starts per fit before averaging seeds. The primary scores use all columns. The additional `free_*` scores rematch clusters on the remaining columns, and `head_acc` uses direct head predictions there. This is transductive evaluation. The raw setup and pretraining times repeat across models sharing a cache. Measure peak RSS on Linux by running `measure_compact('O',false)` and `measure_compact('O',true)` in separate Octave processes, then repeat in reverse order for the same input. This isolates cache management under a common random V6 fit and excludes graph construction.

## V6 · Calibrated two-stage solver

Use `gdnmf_paper` with `gdnmf_v6_config()` for a random-start fit with calibrated output matrices. The latent factors, squared activation, losses (7) and (10), and final code for clustering follow the same model as V5. Only observed labels are passed to the solver. The earlier `gdnmf_paper_config()` remains available for comparisons.

### Quick start

From the repository root, prepare Yale with `python3 experiments/prepare_data.py --only Y`. The following example explicitly opts into the V5 feature initializer. For random initialization, use `a = gdnmf_pretrain(X,o)`. A cache is tied to the values and column order of X.

```matlab
addpath experiments
load data/Y.mat
K = max(y);
rng(151021,'twister')
p = randperm(size(X,2));
J = p(1:ceil(.1*numel(p)));
o = gdnmf_v6_config('fast');
o.seed = 161021;
H0 = paper_seed(X,K,'Y',o);
a = gdnmf_pretrain(X,o,H0);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[score,details] = gdnmf_evaluate(H,y,K,10,171021,J,96);
unobserved = p(numel(J)+1:end);
pred = gdnmf_predict(m,unobserved);
mean(pred(:) == reshape(y(unobserved),[],1))
```

| Profile | MU cap per pretraining subproblem | Projected sweeps | Readout sweeps per accepted step | Alpha with labels |
| --- | ---: | ---: | ---: | ---: |
| `gdnmf_v6_config()` | 300 | 300 | 1 | 100 |
| `gdnmf_v6_config('full')` | 8 | 8 | 1 | 10 |
| `gdnmf_v6_config('fast')` | 8 | 4 | 2 | 10 |

The limits are upper bounds. All profiles use r = 0.3 unless overridden. Optional `gdnmf_v6_config('fast',X,K)` chooses the smallest r on the published grid giving at least K coordinates after two layers. It raises an error if none exists. This changes both layer widths and the optional feature initializer. The width study keeps that comparison separate.

### Changes to optimization

- **Initialization.** A positive scalar rescales the deep reconstruction by its least-squares projection onto X. Three fixed-code multiplicative sweeps initialize W and the applicable label heads. With both branches enabled each starts at half scale. Observed columns are sorted and class rows are canonicalized, then returned in the caller's class order. Renaming class IDs has no effect on the representation.
- **Descent.** Backtracking first checks the projected encoder step with readouts fixed. Readout updates (24)–(26) use the new U for the V step. They are kept only if the loss stays nonincreasing. `m.encoder_loss` records the intermediate objective. Loss accumulation uses double precision, including when the factors are single precision.
- **Computation.** The accepted encoder cache supplies the nonlinear reconstructions. Readout sweeps share Gram products, fixed residual terms and numerators. Backpropagation omits gradients superseded by the multiplicative rules. The fast profile changes the update schedule and can reach a different solution.
- **Scoring.** The accelerated evaluator updates distances to changed k-means centers and falls back to full assignment for ambiguous comparisons. Non-conflicting column maxima initialize Hungarian matching. Pass `false` as the eighth argument to `gdnmf_evaluate` to use full assignment. The parity tests compare raw cluster IDs, iteration counts and both sets of metrics.

### Reproduce the paired experiments

```sh
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; test_gdnmf; test_v2; test_v3; test_v4; test_paper; test_v6; test_evaluator"
octave-cli -qf --eval "addpath experiments; run_v6('data','v6_runs')"
python3 experiments/v6_summary.py v6_runs --out v6_results
octave-cli -qf --eval "addpath experiments; time_evaluator('data','time_eval.csv',6,5)"
```

To run a single case, use `v6_suite('Y','data','v6_runs',21,'confirm')`. The complete summary expects all blocks. Each file records ten k-means++ starts on one representation for each method. Average these starts first. Each seed specifies the split, pretraining and k-means streams using the V5 offsets. A separate stream at 181000 plus the seed shuffles only the observed label values. All fits are transductive.

| Block | Seeds | Comparisons |
| --- | --- | --- |
| warm | 11–13 | Fixed feature seed, pretrained H, V5 at alpha 100 (old) and 10 (matched), V6 at 100 (strong) and 10 (full), shuffled labels, both unsupervised models. Also compare architectures on Yale, COIL20 and CMUPIE. |
| random | 11 | No feature seed. Up to 80 pretraining iterations per subproblem followed by 8 refinement sweeps. |
| speed | 11–13 | Cycle the timing order of matched, full and fast. Repeated fits are replication checks. Timers cover refinement and readout initialization. They exclude shared preprocessing, pretraining, verification and evaluation. |
| confirm | 21–23 | Additional masks with the fixed fast profile, V5 controls and shuffled training labels. Keep this block visible when reporting pooled six-seed means. |
| ablate | 21–23 | Same fast profile with basis-only, feature-only, shallow-only and deep-only controls. Compare both layers of the same unsupervised fit. |
| width | Both sets | Check the optional width rule on ARface, the one benchmark where the rule changes r. |

The output includes per-fit means, Table 2 deltas, signed paired differences, timing ratios and replication checks. All reported final losses are reconstructed independently in double precision. Only compare losses for the same alpha and targets. `head_acc` uses the fitted label heads on unobserved columns with no cluster rematching. `head_mse` is the mean squared Euclidean error per unobserved example. The auxiliary `free_*` clustering metrics use a separate optimal assignment on that subset. The same unobserved features are present during training.

The optional feature seed uses dataset-specific transforms developed on these benchmarks. Compare the initial and pretrained codes before attributing gains to the learned layers. Repeated masks test sensitivity on the same public feature matrices. Original data fingerprints and evaluation conventions remain uncertain, as detailed below.

### Additional checks

The following commands run a longer random-start control, a separate 20-seed COIL20 check and a paired CPU benchmark.

```sh
octave-cli -qf --eval "addpath experiments; for d={'Y','O','AR','C','P27'}, check_default(d{1}); end; coil_stability"
python3 experiments/v6_extra.py v6_checks
octave-cli -qf --eval "addpath experiments; time_readouts('data','readouts.csv',3,64)"
```

- `check_default` uses the two-layer prefixes of the random five-layer pretraining cache from the V5 paper suite, seed 1. The caps are 300 pretraining and 300 refinement steps. No feature initializer is used. Prefix sharing changes the random draws relative to a standalone two-layer pretrain.
- `coil_stability` repeats the warm fast profile on COIL20 with seeds 31–50. It scores the initial representation, unsupervised fit and supervised fit with paired clustering starts. Keep these results separate from the five-dataset experiments.
- `o.flush_readouts = true` optionally sets positive subnormal values of W, U and V to zero after multiplicative updates. It leaves CPU settings unchanged. The default is false. Multiplicative updates cannot revive a zero entry, so a run can change numerically. Measure the tradeoff on your own hardware. `time_readouts` uses fixed-step unsupervised COIL20 fits and records relative errors, subnormal counts and raw cluster disagreements.

## V5 · Original two-stage comparison

Use **V5** for the two-stage algorithm in Sections 4 and 5. The default `gdnmf_paper` uses random NMF initialization, separate layer widths, the square activation, and the actual final code for clustering. The optional feature initialization and the earlier versions below are separate experiments.

## V5 quick start

Prepare the public data with `python3 experiments/prepare_data.py --only Y` or supply a nonnegative features-by-samples matrix. Use a known class count and one class ID in 1..K per observed column. Unsupervised training requires no labels.

```matlab
addpath experiments
test_paper
load data/Y.mat
K = max(y);
rng(151001,'twister')
p = randperm(size(X,2));
idx = p(1:ceil(.1*numel(p)));
o = gdnmf_paper_config();
o.seed = 161001;
a = gdnmf_pretrain(X,o);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
[H,m] = gdnmf_paper(X,idx,y(idx),K,o,a);
[score,details] = gdnmf_evaluate(H,y,K,10,171001,idx,96);
```

Omit the last argument to pretrain within each fit. A cache keeps the input for an exact check of values and column order. Reuse it across label splits and shorter prefix models with identical data, decay and precision. The cache determines the pretraining options, including its seed. Keep independent caches when testing initialization variability.

### Equation mapping

- **Pretraining (11)–(16).** As in the authors' `initialize.m`, first factor X into F1 and B, then B into S1 and G1. Factor the elementwise square roots of successive F and G by alternating multiplicative updates (MU). The first width is `ceil(r*min(size(X)))`. Reapply the ceiling to r times the previous width at each layer, with no lower bound at K.
- **Objectives (7) and (10).** Reconstruct X with F1 S1 G1 + W Gm. Add the squared error of U G1 + V Gm only on observed columns, weighted by alpha. Empty indices or zero alpha disable supervision. The solver never receives the remaining targets. Fit all columns transductively.
- **Fine-tuning (18)–(26).** Differentiate F, S, G and both chains at one iterate. Recompute all nonlinear layers at each trial, then update W, U and V by MU, using the new U in the V denominator. Retain nonnegative parameters. `test_paper` checks the pretraining factors, a full update, explicit dense masks, branch ablations, both precisions and invalid caches.
- **Implementation choices.** The upstream release lacks a complete projected-gradient helper and original scoring routine. We scale each feasible gradient by its parameter norm divided by the gradient norm, project to the nonnegative orthant and backtrack on the joint objective. The initial step is 0.01. Default single precision, an epsilon in MU denominators, and zeroing pretraining factors below the square root of the smallest positive normal value reduce cost and numerical problems. Use `o.precision='double'` for higher precision. Numerical paths can vary with BLAS and runtime.
- **Efficiency.** Pretraining reuses Gram products for the next update and the residual norm, with a direct fallback near cancellation. Observed columns replace the dense mask throughout. `time_paper` alternates two orders and compares one MU sweep plus its stopping statistic with the direct matrix products. It checks both factors and measures loss errors against a separate double residual outside the timers. These timings describe one kernel, excluding clustering and other training stages.

### Reproduce V5

Requires Python 3.8+, NumPy and SciPy for public data preparation. The summary uses only the standard library. Run from the repository root in a fresh output directory.

```sh
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; test_gdnmf; test_v2; test_v3; test_v4; test_paper"
octave-cli -qf --eval "addpath experiments; run_paper('data','paper_runs')"
python3 experiments/paper_summary.py paper_runs --out paper_results
octave-cli -qf --eval "addpath experiments; time_paper('data','paper_time.csv',6); paper_permutation('data','permutation.csv'); paper_grid('Y','data','sensitivity')"
```

The MATLAB function calls also work individually. For example, run `paper_suite('Y','paper')` for only the Yale main comparison. Run `paper_grid` for one dataset at a time to score all five decay rates, each with zero and the six published positive alpha values. It trains two layers directly. The main suite pretrains five layers on both sides and shares prefixes for paired comparisons. Extra draws for left layers therefore change the random right initialization relative to a standalone two-layer call.

| Study | Protocol |
| --- | --- |
| paper | Global maximum scaling, random MU, depth 2, r = 0.3, alpha = 100 for GD²NMF, 300 steps per subproblem and 300 refinement steps at most, relative tolerance 1e-4. This fixed setting comes from Fig. R4. Table 2 does not specify a unique setting per dataset. |
| structure | Same prefixes on Yale, COIL20 and CMUPIE. Up to 12 steps of refinement. Compare full, basis-only, feature-only, shallow, deep, depths 1–5 and both layers of the unsupervised fit. Changing depth also changes width. |
| subset | CMUPIE nested subsets of 10 to 60 classes (seed 150071), full versus shallow and deep, with caps of 40 and 12. |
| ratios | CMUPIE nested 10–40% masks, same caps as structure. The supplement's Table R2 has distinct NMI references. SGDNMF values in the summary are published comparisons only. |
| warm | Optional V4 feature initializer, 3 seeds, 8 MU steps per subproblem and 8 refinement steps at most. Normalize X by column L1 norms then global maximum. Use r = 0.5 on Yale and ARface, 0.3 elsewhere. Track the seed, pretraining and both final models separately. |
| warm_raw | Same 3 seeds and short budget as warm. Keep the global maximum scaling of paper and use r = 0.3 throughout. |
| scale, raw_short | First split controls with random initial coefficients and the same settings as warm and warm_raw respectively. |
| warm_check, warm_ratios, alpha_demo | First-split warm ablations and CMUPIE ratios at alpha = 100. Alpha_demo repeats warm semi-supervision at alpha = 0.1 for all 3 seeds. |

To try the short-budget warm_raw experiment with the same X, K and idx as the quick start, use the following calls. Replace the dataset ID when changing benchmarks.

```matlab
o = gdnmf_paper_config();
o.seed = 161001;
o.pre_iter = 8;
o.max_iter = 8;
H0 = paper_seed(X,K,'Y',o);
a = gdnmf_pretrain(X,o,H0);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
[H,m] = gdnmf_paper(X,idx,y(idx),K,o,a);
[score,details] = gdnmf_evaluate(H,y,K,10,171001,idx,96);
```

**Attribution.** `paper_seed` computes an optional initialization from X and K only, using dataset-specific V4 maps developed on these benchmarks. It repeats and rescales rows or compresses with an SVD to match the last right width. CMUPIE additionally cubes and normalizes the columns. The feature seed is fixed across splits and initializes only the final right NMF coefficients. All factors are trained afterwards. The fitting objectives and clustering procedure stay the same. Compare against the seed itself before attributing any gains to deep learning. `paper_permutation` reorders CMUPIE before initialization and verifies that a separate permutation of scoring labels leaves all cluster assignments unchanged.

**Evaluation.** The split, fitting and scoring seeds are 151000, 161000 and 171000 plus the seed index. Reserve a random ceiling of 10% of columns for labels unless varying the ratio. Report all ten k-means++ starts on Gm for each fitted model. Metrics are Hungarian ACC, arithmetic NMI and micro purity. The auxiliary `free_*` columns rematch clusters on the same reserved mask's complement, including for unsupervised controls. `layer1` reuses the unsupervised fit. Shared pretraining times and step counts include all computed layers and repeat in dependent rows. Count them once. The seed-only row carries metadata from the associated run.

**Interpretation.** `paper_summary.py` checks completeness, ranks, label budgets, loss components, restarts and metric bounds before writing per-fit means, paired model-minus-control differences, Table 2 gaps and a separate R2 comparison. It compares unrounded means and reports seed counts and between-seed deviations. The original file hashes, split indices and exact metric conventions are unavailable. In particular some published purities are below ACC, which is impossible for micro purity with the same assignments. See the data notes below. Matching a printed value is descriptive and does not establish statistical superiority.

## Earlier implementations


The MATLAB / Octave solvers optimize the two-sided square-activation objective in equations (7) and (10). **V4** adds compact prototype embeddings, class-invariant supervision and transductive head predictions. **V3** uses a spherical dictionary and can train without a sample graph or any labels in the starting codes. **V2** uses a graph that can be cached. **V1** retains the random-start implementation. All versions accept compact supervised targets, with one observed class ID per index.

## V4 quick start

From the repository root, use a nonnegative features-by-samples matrix `X` and a known class count `K`. Pass one class ID in 1..K per observed index. The benchmark files are scaled by a single global maximum.

```matlab
addpath experiments
test_gdnmf
test_v2
test_v3
test_v4

% Prepare the public data first, using the command below.
load data/Y.mat
K = max(y);
rng(121001,'twister')
p = randperm(numel(y));
q = ceil(.1*numel(y));
idx = p(1:q);
o = gdnmf_v4_config(X,K,'Y');
o.seed = 131001;
[Hu,mu] = gdnmf_v4(X,[],[],K,o);
plain = o;
plain.balance = 0;
[H,m] = gdnmf_v4(X,idx,y(idx),K,plain);
[Ha,ma] = gdnmf_v4(X,idx,y(idx),K,o);
[score,details] = gdnmf_evaluate(H,y,K,10,141001,idx,96);
free = p(q+1:end);
[pred,scores,bounded] = gdnmf_predict(m,free);
mean(pred == y(free))
```

- **Initialization.** The generic configuration `gdnmf_v4_config(X,K)` uses cosine features and no labels in the dictionary. Benchmark presets keep the V3 feature maps. ARface and CMUPIE use a normalized prototype affinity, an eigendecomposition of size at most `o.rank`, and four alternating orthogonal rotations and nonnegative projections. Caltech uses the leading nondegenerate centered directions of the compressed banks. COIL20 uses grouped Lloyd sums to avoid dense one-hot products. Floating-point changes can affect near ties.
- **Label handling.** With `balance=0`, the observed classes enter only the objective. Positive balance in a preset adds K separate kernel ridge channels, ordered by first observed sample index. Class numbering cannot decide which prototype is reinforced. The learned heads are returned in the original class vocabulary. The extra channels change the latent dimension. Compare architectures at the same initialization and rank. A zero alpha in the one-call solver disables both label paths.
- **Refinement.** The objective and square activations are unchanged. When widths match, the identity factor and an elementwise square root reproduce the initial basis up to rounding. Both factors can move during fitting. A feature-only ablation can now start at the same reconstructed data. The compact solver uses equal widths by default. The original paper sweeps decreasing widths. This is a modified optimization and initialization protocol.
- **Scoring.** Cluster the final H for Table 2 comparisons. The seventh argument of `gdnmf_evaluate` caps a double Gram matrix for k-means++ seeding in MiB. Zero (default) or an insufficient budget uses streaming products. Fitting needs no such matrix. `details.unlabeled` rematches clusters on the complement. `gdnmf_predict` instead reads the learned label heads with no assignment or access to scoring labels. It uses the unlabeled columns of the original transductive fit. Tied or zero maxima return 0 and count as incorrect. The raw scores are uncalibrated and can be very large with repeated squaring. The optional third output projects each column onto the probability simplex. It bounds squared error against any one-hot label by 2. It does not calibrate the probabilities or change clustering or hard predictions.
- **Repeated fits.** Give `gdnmf_v4` matching cell arrays of indices and labels, for example `Hs = gdnmf_v4(X,{[],idx},{[],y(idx)},K,o)`. This computes the dictionary once, then fits independent models with exactly the same options. Request only Hs when you do not need the parameter structures. To vary settings between fits, reuse `d = gdnmf_anchors(X,K,o)` when the order, features, embedding, precision and dictionary options stay fixed. Then call `H0 = gdnmf_codes(d,idx,y(idx),o)` and `[H,m] = gdnmf_refine(X,H0,idx,y(idx),K,o)`. These lower-level functions deliberately separate the two sources of supervision. To disable the kernel ridge path set `balance=0` before computing the codes.

## Reproduce V4

Use GNU Octave 9.4 or MATLAB and Python with NumPy, SciPy and pandas. The tests have been exercised on Octave. Licensed MATLAB execution remains unverified.

```bash
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; run_v4('data','v4_runs')"
python3 experiments/v4_summary.py v4_runs --out v4_results
octave-cli -qf --eval "addpath experiments; check_v4_batch('data','v4_extra')"
octave-cli -qf --eval "addpath experiments; check_v4_labels('data','v4_labels.csv')"
octave-cli -qf --eval "addpath experiments; time_v4('data','v4_times.csv',4)"
```

For a single check, prepare Yale with `--only Y` and run `paired_v4('Y','main')`. The summary validates a complete run in a dedicated output directory. V3 and earlier interfaces keep their defaults.

| Study | Comparisons |
|---|---|
| Main | Five splits. Frozen dictionary (`start0`), unsupervised, supervision in the loss alone (`loss_only`), frozen label-assisted codes (`start10`), and joint training from them (`guided`). Also score the first-layer features of each fit. |
| Previous version | Compare V3 and V4 guided fits on the same first three splits. |
| Structure | On COIL20, CMUPIE and Yale, compare with `loss_only` on three splits. Retrain with one side, a single branch, tied observed codes or depths 1, 3, 4 and 5. Depth 2 is the reference. |
| Subsets | On CMUPIE, take nested sets of 10 to 60 classes from one permutation (seed 4907) and two splits each. Refit both individual branches and the joint model without kernel ridge. |
| Label budget | On CMUPIE, use nested 10–40% masks. The 10% rows come from main and structure. Tying codes is a constraint control, not an implementation of SGDNMF. |
| Batch processing | Compare three independent guided fits with one three-mask call on Yale, COIL20 and CMUPIE. Check exact equality. In a separate depth stress test, compare raw and projected squared error on the unobserved columns. |
| Invariance and timing | Reverse the observed Yale class IDs, then compare centered code Gram matrices and head outputs. Time complete guided fits including preprocessing and excluding clustering. Alternate order and discard a warmup pair. |

The split, fit and clustering seeds are 121000, 131000 and 141000 plus the split index. Each fit is scored with ten starts. Split-level averages are the units for comparisons. With a fixed dictionary and exact lift, repeated unsupervised fits can differ only in clustering starts. The pair table is model minus control. For MSE and losses, smaller is better. Layer rows reuse the fit diagnostics. Only their clustering scores change. The basis-only model has no nonlinear feature chain and is linear in H. Depth comparisons keep the final dimension fixed. Presets were developed on these public data families. The original input hashes and original metric helper are unavailable. Numerical comparisons with printed values are descriptive. The V1 protocol notes below also apply to metric definitions.

## V3 quick start

Use a nonnegative features-by-samples matrix `X`, a known number of classes `K`, and one-based class IDs. Scale the benchmark input by its positive global maximum. Run from the repository root.

```matlab
addpath experiments
test_gdnmf
test_v2
test_v3

% After preparing the example data
load data/Y.mat
K = max(y);
rng(91001,'twister')
p = randperm(numel(y));
idx = p(1:ceil(.1*numel(y)));
o = gdnmf_v3_config(X,K,'Y');
o.seed = 101001;
[Hu,mu] = gdnmf_v3(X,[],[],K,o);
plain = o;
plain.balance = 0;
[H,m] = gdnmf_v3(X,idx,y(idx),K,plain);
[Ha,ma] = gdnmf_v3(X,idx,y(idx),K,o);
[score,details] = gdnmf_evaluate(H,y,K,10,111001,idx);
mean(details.unlabeled,1)
```

- `gdnmf_v3_config(X,K)` uses cosine geometry and `balance=0`. The label-free dictionary sees only X and K. With observations, the two nonnegative heads fit the label term in equation (10). A zero alpha disables both uses of labels in the one-call interface.
- The optional third argument selects a public-matrix preset. The image transforms, dictionary and optional kernel ridge initializer are extensions to the published protocol. Set `balance=0` on any preset to retain its feature transforms and disable label-assisted initialization. This is the `loss_only` condition. Use empty labels for `unsup`. The preset's positive balance enables `soft`, which uses both label paths.
- `m.init` contains the pretraining codes. `m.history` records total loss, reconstruction loss and weighted label loss. `m.G1` gives the reconstructed first-layer features. The two label heads share a nonnegative least-squares update after each accepted projected step. Set `head_steps=0` to use the previous joint gradient scheme.
- For repeated masks, reuse `d = gdnmf_dictionary(X,K,o)` on identical inputs with matching order, feature settings, rank and precision. Then use `start = gdnmf_codes(d,idx,y(idx),o)` and `[H,m] = gdnmf_refine(X,start,idx,y(idx),K,o)`. Lower-level calls deliberately separate the two label paths.

| Preset | Feature geometry before prototype learning |
|---|---|
| O | COIL20 intensities, reflected images, spatial gradients and within-image row quantiles |
| AR | ARface intensities after removing leading directions of variation |
| P27 | CMUPIE pose 27, local contrast and removal of leading directions |
| Y | Yale log intensities and principal components |
| C | Caltech101-20 LBP features, partial whitening and a compressed ensemble of spherical dictionaries |

For a fixed dictionary width and feature dimension, prototype assignment uses a sample-by-prototype block. The optional kernel ridge path solves a dense system of size q, the number of labeled examples, and predicts in batches. It requires quadratic storage and cubic solve time in q. For a large labeled set use `balance=0`. Preprocessing costs can dominate a single fit, especially for wide image descriptors.

## Reproduce V3

Install NumPy, SciPy and pandas for data preparation and aggregation. The solvers and clustering code require no optional Octave packages. Tested in GNU Octave 9.4.0. MATLAB has not been tested on a licensed runtime.

```bash
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; run_v3('data','v3_runs')"
python3 experiments/v3_summary.py v3_runs --out v3_results
octave-cli -qf --eval "addpath experiments; time_v3('data','v3_times.csv',2)"
```

For a smoke test, prepare only Yale with `--only Y` and call `paired_v3('Y','main')`. Full aggregation requires all groups. The summary script checks the design, restarts, losses and scores. It writes `v3_trials.csv`, `v3_comparison.csv` and `v3_pairs.csv` locally. Pass the generated trials file instead of the run directory to recompute the two summaries.

Splits, fitting and clustering use 91000, 101000 and 111000 plus the one-based seed. Each model is evaluated on the last-layer columns with ten greedy k-means++ restarts, averaged within seed before comparisons. The five main seeds use the same exclusions even for label-free controls. The `free_*` scores independently rematch clusters on those remaining samples. All samples participate in reconstruction and clustering. Performance is transductive and the presets were developed on these public benchmark families. See [prepare_data.py](experiments/prepare_data.py) for data provenance and [paper.csv](experiments/paper.csv) for the numerical references.

The `control` and `core` groups together provide five loss-only fits. `structure` and `core_structure` share masks and ranks and test both types of initialization. Depth comparisons fix the last-layer rank. The tied-code control projects observed same-class codes onto equality and retains the label loss. This isolates one constraint and does not implement SGDNMF. CMUPIE subsets use nested classes selected with seed 1701. Ratio experiments use the first two masks at increasing label budgets. The timing script includes fresh preprocessing and omits clustering. Compare the two presets within each trial.

## V2 quick start

```matlab
o = gdnmf_config(X,K);               % optional third argument for a benchmark preset
[H0,m0] = gdnmf_v2(X,[],[],K,o);    % no labels
[H,m] = gdnmf_v2(X,idx,y(idx),K,o); % idx is a vector of observed sample indices
[scores,details] = gdnmf_evaluate(H,y,K,10,123,idx);
mean(details.unlabeled,1)
```

For many masks on the same matrix, build `cache = gdnmf_graph(X,K,o)` once. Call `start = gdnmf_warm(cache,idx,y(idx),o)` for each mask, then `[H,m] = gdnmf_refine(X,start,idx,y(idx),K,o)`. Rebuild the cache when the data, their order, rank or graph options change. The one-call interface disables both label paths when alpha is zero. The lower-level functions deliberately allow separate controls. For large datasets, `gdnmf_fit(X,idx,y(idx),K,struct('init','prototype'))` avoids the neighbor graph and spectral solve.

## Reproduce V2

Use Python with NumPy, pandas and SciPy for input preparation and aggregation. The fitting code uses MATLAB or GNU Octave without add-on toolboxes. Tests ran in GNU Octave 9.4.0. No licensed MATLAB runtime was tested.

```bash
python3 experiments/prepare_data.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
octave-cli -qf --eval "addpath experiments; run_v2('data','paired_runs')"
python3 experiments/v2_summary.py paired_runs --out reproduced
```


For a short run, prepare Yale with `python3 experiments/prepare_data.py --only Y` and call `paired_v2('Y','main','data','paired_runs')` after adding the experiments folder. The summary script requires the full design. It produces `v2_comparison.csv`, `v2_pairs.csv` and `v2_trials.csv` locally. Recreate summaries from those trials with `python3 experiments/v2_summary.py reproduced/v2_trials.csv --out check`.

The main group uses five masks, with ten independent k-means++ starts averaged for each fit. In each run, the same random columns are excluded for the additional `free_*` scores, including the label-free controls. The CSV field `observed` gives this exclusion count. Unsupervised fits receive no labels. The other groups compare the initialization and label loss, one-sided and single-branch models, tied codes, layer depth, different class subsets and label fractions. The `plain` group uses a shared graph-free start. The tied-code control tests an equality constraint without implementing SGDNMF. All samples participate in reconstruction and clustering.

For paired runtime measurements use `time_v2('data','v2_final_timing.csv',2,false)` to alternate V1 and V2 fits with a fresh graph, excluding clustering. Run `check_v2_diffusion('data','v2_diffusion.csv')` to compare the two equivalent matrix layouts for label propagation. Keep BLAS single-threaded and report the number of pairs and host load.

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

- To try the short-budget warm_raw experiment with the same X, K and idx as the quick start, use the following calls. Replace the dataset ID when changing benchmarks.

```matlab
o = gdnmf_paper_config();
o.seed = 161001;
o.pre_iter = 8;
o.max_iter = 8;
H0 = paper_seed(X,K,'Y',o);
a = gdnmf_pretrain(X,o,H0);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
[H,m] = gdnmf_paper(X,idx,y(idx),K,o,a);
[score,details] = gdnmf_evaluate(H,y,K,10,171001,idx,96);
```

**Attribution.** Clustering the warm start alone already exceeds all 30 targets. On COIL20 the full semi-supervised approach improves ACC from .8092 at initialization to .8224. On ARface the same comparison falls from .7511 to .7024. The mean objective decrease during fine-tuning is 29.55% across 50 main fits. Reconstruction and clustering quality are separate outcomes.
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
