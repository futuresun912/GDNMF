# GDNMF and GD²NMF

MATLAB / GNU Octave implementation of **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning**, IJCAI 2023, pp. 4486–4494.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [DOI](https://doi.org/10.24963/ijcai.2023/499) · [Original implementation and supplement](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a)

## Quick start

V12 uses nonnegative random starting factors and two nonlinear chains. The fitted last-layer code H is the only clustering input. Training retains the objectives in Eqs. (7) and (10), the shallow term, square activations and observed-label mask. The pretraining and search directions differ from the released algorithm. Use `gdnmf_paper_config()` for the earlier paper-oriented settings.

Prepare Yale with `python3 experiments/prepare_data.py --only Y` from the repository root. Columns of X are samples. J indexes only the observed labels. The same label-free pretraining can be reused for both objectives.

```matlab
addpath experiments
load data/Y.mat
K = 15;
seed = 241;
rng(151000+seed,'twister')
order = randperm(size(X,2));
J = order(1:ceil(.1*size(X,2)));
o = gdnmf_v12_config(X,K);
o.seed = 161000+seed;
a = gdnmf_pretrain(X,o);
[H,m] = gdnmf_paper(X,J,y(J),K,o,a);
[Hu,mu] = gdnmf_paper(X,[],[],K,o,a);
scores = gdnmf_evaluate(H,y,K,10,171000+seed,J,96)
```

| Profile | Usage |
| --- | --- |
| `joint` | Default three-sweep solver with all observed references |
| `short` | First two sweeps of the same trajectory, checked against the full run |
| `code` | Remove the deep view from the similarity calculation, keeping all factors trainable |
| `bounded` | Experimental approximation with up to four groups per observed class. Can reduce ACC substantially |

For example, use `gdnmf_v12_config(X,K,'short')`. For earlier configurations and historical experiments, see [V1–V11](HISTORY.md).

## Paired results

| Dataset | GDNMF ACC | NMI | Purity | GD²NMF ACC | NMI | Purity |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| COIL20 | 0.6528 | 0.7731 | 0.6762 | 0.8451 | 0.8769 | 0.8562 |
| ARface | 0.6498 | 0.8296 | 0.6779 | 0.6991 | 0.8476 | 0.7207 |
| CMUPIE | 0.9548 | 0.9834 | 0.9601 | 0.9646 | 0.9878 | 0.9697 |
| Yale | 0.4949 | 0.5483 | 0.5104 | 0.5276 | 0.5761 | 0.5410 |
| Caltech101-20 | 0.4560 | 0.5255 | 0.7024 | 0.5991 | 0.5929 | 0.7773 |

**Paper comparison.** On seeds 241–246, 30/30 V12 means reached the corresponding Table 2 values. V11 reached 30/30 on the same runs. The individual V12 seed count was 180/180. These are point comparisons. Other authors' baselines were not rerun.

| Semi-supervised comparison | V11 | V12 | V12 with H-only transport |
| --- | ---: | ---: | ---: |
| Main mean ACC | 0.7271 | 0.7271 | 0.7324 |
| ACC on unobserved columns | 0.7176 | 0.7145 | 0.7201 |
| Additional masks, mean ACC | 0.7258 | 0.7339 | 0.7294 |

Both V12 configurations retain the two factor chains. The H-only option changes the gradient transport, with 180/180 individual scores at or above paper targets. The direct head on unlabeled columns scored 0.6280 for V12 and 0.5869 for V11. It is separate from clustering.

**Contribution of the two sides.** V12 exceeded both shorter-chain variants in 2/6 comparisons plotted in Figure 2. With both sides trainable, it beat both single-side freeze controls on ACC in 13/30 paired trials and on training loss in 30/30. With matched accepted steps the counts were 10/30 and 30/30. In a separate hidden-entry experiment, synchronized V12 had lower RMSE than both single-side controls in 30/30 trials. With H-only transport the corresponding ACC counts for ordinary and matched steps were 18/30 and 16/30. Its shorter-chain count was 2/6. The independent benefit for clustering varies across settings.

**Architecture.** In the fixed-parameter depth sweep, the two-layer model gave the highest average NMI on 2/3 datasets. In the CMUPIE class-count experiment the combined branch exceeded both single branches in 0/6 plotted settings.

**Cost and accuracy.** Across the 60 paired standalone fits, median CPU ratios (V11 time divided by V12 time) were 0.961× for the full solver and 1.092× for two sweeps. The latter achieved 0.6973 mean semi-supervised ACC. A second timing run on the semi-supervised solvers used all six orders and measured 0.891× for V12 and 0.930× for H-only transport relative to V11. V11 was faster on median CPU time than either full V12 option. Concurrent jobs affect timing. For 16,384 synthetic columns, grouping accelerated the transport kernel alone by 12.83×. On two real-data splits, grouping changed ACC by -11.80 percentage points on COIL20 and -8.94 on Caltech101-20. Exact transport remains the default.

The five public matrices match the dimensions in Table 1. Original file hashes and label masks are unavailable. These datasets informed development, so new seeds measure repeatability on the same samples. Scores use the arithmetic mean of ten k-means++ runs for each representation, then the mean over six seeds. The main scores include all columns. Scores with the `free_` prefix rematch clusters on unobserved columns only. These are transductive measurements. The code never uses those withheld labels to select steps, fit factors or choose clustering starts.

## What changed in V12

For the semi-supervised update, let A = F̂₁ S and G = Ĝ₁ at the current iterate. Each row j of G is weighted by the Euclidean norm of column j of A. This is the diagonal approximation to the squared distance induced by AᵀA. Reciprocal positive rescaling of a column of A and a row of G leaves this view unchanged.

The proposed H update transports **only the observed gradient columns**. A blocked softmax mixes two cosine similarities with weights 1−w and w, respectively, on H and the weighted G. Without a deep branch, w is zero. No spectral decomposition is used. The resulting direction is a heuristic. The solver checks feasibility and descent and retains the two V11 objective checks before accepting the encoder step and readout updates.

The first applicable row selects the four entries of `o.transport`. The rules are empirical and use input statistics. The V11 initialization, radii, supervision weight and step safeguards remain in effect.

| Input condition | Inverse temperature | Deep weight w | Base mixing ratio | Feedback coefficient |
| --- | ---: | ---: | ---: | ---: |
| V11 cosine transport already enabled | 150 | .25 | 10 | 0 |
| More features than samples | 8 | 0 | 5 | 0 |
| Other inputs | 10 | .25 | 2 | 5 |

In the last two rows, center each view over samples before computing cosines. On the first sweep the ratio is the base value. Subsequently multiply the base by `1 + min(3, coefficient * max(0,g) / step)`, where g is the previous fractional decrease in reconstruction loss before the readouts were refitted. See `m.mixing` and `m.encoder_rec_gain`. The V12 changes to gradient transport do not apply to unsupervised fits.

**Cost.** With q observed labels and n samples, the exact transport kernel uses q × n similarities computed in blocks of 256 columns. At a fixed labeled fraction its arithmetic grows quadratically with n. With `bounded`, cyclic groups within each observed class average the unit features and label derivatives. The softmax weights include group multiplicities. This limits reference count to `min(q, K * o.groups_per_class)`, giving linear transport work at fixed widths, K and group cap. Grouping is exact for identical references within each group. All labels in J remain in the original loss. The benchmark includes both approximation error and CPU cost. The independent evaluator can additionally cache a Gram matrix under a size cap.

**Other optimizations.** Wide input matrices reuse Gram products to check pretraining loss, with explicit residuals near cancellation. A synchronized replay skips a model if it already accepted the requested sequence from the same starting state. This cache stores step vectors only.

## Experiments and controls

| Output | Question |
| --- | --- |
| `table2.csv` | Which mean scores reach the corresponding GDNMF or GD²NMF value? |
| `figure2.csv` | Does the joint model beat each shorter chain? The six plotted settings use NMI and Purity on CMUPIE, COIL20 and Yale |
| `structure.csv` | How do the shallow, deep and combined models behave on nested CMUPIE subsets of 10 through 60 classes? The 68-class fit connects to the main run |
| `depth.csv` | How does NMI change over one to five layers at fixed decay .3 and label weight 100? Width also changes with depth |
| `confirmation.csv` | Do V11, V12 and the H-only transport change the comparison on seeds 261–263 with the same label-free V12 cache? |
| `stability.csv` | How much do paired effects vary by seed and when omitting one dataset from the macro average? |
| `code_*.csv` | Which effects remain when H alone defines similarity? Additional timings use each of the six orders of three full profiles once per dataset |
| `effects.csv`, `schedules.csv` | How does freezing either side affect clustering and loss under ordinary and synchronized steps? |
| `hidden*.csv` | Can models recover about 10% randomly hidden entries of preprocessed X? Row-mean imputation uses visible values only |
| `timing.csv`, `kernel.csv`, `bounded.csv` | What are the paired fit costs, isolated transport costs and grouping accuracy trade-offs? |

Freezing the left side fixes F and L, freezing the right side fixes R. Both retain H, S and the readouts. The synchronized checks impose the same accepted step sequence within each version's four variants. The two versions may have different sequences. The `code` and `steady` controls respectively set the deep similarity weight or the mixing feedback coefficient to zero. When the original value is zero the control duplicates the main fit.

## Reproduce V12

Use Python 3 with NumPy and SciPy for data preparation and the standard library for aggregation. The commands below use GNU Octave. Tests ran under Octave 9.4.0 and single-thread OpenBLAS. MATLAB has not been verified. From the repository root, use a fresh output directory for each study.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python3 experiments/prepare_data.py
octave-cli -qf --eval "addpath experiments; test_v10; test_v11; test_v12"
python3 experiments/test_v12_summary.py
python3 experiments/test_v12_diagnostics.py
octave-cli -qf --eval "addpath experiments; run_v12('data','v12_runs')"
octave-cli -qf --eval "addpath experiments; for d={'Y','O','AR','C','P27'}, v10_holdout(d{1},'data','held',241:246,'joint',12); v10_holdout(d{1},'data','held11',241:246,'control',12); v10_holdout(d{1},'data','held_sync',241:246,'sync',12); v10_holdout(d{1},'data','held_sync11',241:246,'sync',11); v10_timing(d{1},'data','timing',241:246,12); end"
octave-cli -qf --eval "addpath experiments; v10_structure('data','structure',241:246,12); v12_depth('data','depth'); v12_scaling('data','scaling'); v12_confirmation('data','confirmation'); v12_code_check('data','code_check')"
python3 experiments/v12_summary.py v12_runs --held held --control-held held11 --sync-held held_sync --sync-control-held held_sync11 --structure structure --timing timing --depth depth --scaling scaling --confirmation confirmation --code-check code_check --out v12_results
```

A single-block smoke test is `v12_suite('Y','data','smoke',241,'joint')` with experiments on the path. Keep that directory separate from the complete study. For independent timings, each standalone fit is charged one pretraining and one refinement after warm-up. Clustering, I/O and diagnostic replays are excluded.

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
