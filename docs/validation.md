# Validation on five public datasets

[Method](method.md) · [Reproduce the study](../experiments/README.md) · [Reference values](../experiments/archive/paper.csv)

**V17 had the highest mean accuracy on the main splits.** V18 `fast` reduced the cost of refinement and stayed close to V17. V18 `joint` added feedback from both transforms and lost accuracy on four of the five datasets.

## Clustering

We used six paired seeds (801–806) per dataset, a known cluster count and 10% observed labels rounded up. We averaged ten k-means++ starts per fit and weighted datasets equally. All samples supplied features. Unlabeled ACC uses a separate cluster matching on the unobserved columns. The common unsupervised ACC was 63.90%.

| Semi-supervised solver | ACC | NMI | Purity | Unlabeled ACC | Table 2 means | Per seed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| V17 | 73.96% | 79.39% | 78.09% | 73.04% | 30/30 | 179/180 |
| V18 fast | 73.77% | 79.29% | 77.97% | 72.89% | 30/30 | 176/180 |
| V18 joint | 72.79% | 78.20% | 76.71% | 71.87% | 29/30 | 169/180 |

The last two columns count scores reaching the corresponding GDNMF or GD²NMF mean in the [paper](https://ijcai.org/proceedings/2023/0499.pdf). Both include the shared unsupervised results. The one missed mean was Yale semi-supervised ACC at 50.44% for joint versus 50.91% published. Fast was a follow-up on the same splits.

Compared with V17, fast gained ACC on COIL20 and CMUPIE. Its overall change was −0.190 percentage points (95% interval −0.699 to +0.346). Joint lost 1.173 points (−1.746 to −0.601), with the largest decline on Yale. The intervals use 5,000 paired seed resamples within each fixed dataset. They describe split and initialization variability.

## Does updating both sides help?

Each quartet shared its starting factors and three accepted step sizes. We froze the left transforms, right transforms, both or neither. The margin compares full ACC with the higher single-side ACC on each split. This is a stringent benchmark because the stronger side may vary across seeds.

| Solver | Loss reduction wins | ACC wins | ACC margin | ACC wins with shared center IDs | Shared-center margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| V17 | 24/30 | 11/30 | −0.293 pp | 11/30 | −0.095 pp |
| V18 joint | 24/30 | 9/30 | −1.099 pp | 6/30 | −0.458 pp |

Fixing the starting sample IDs for k-means across both versions and all freezes left the conclusion unchanged. More frequent training-loss improvements did not translate into a consistent clustering advantage. The separate Figure 2 comparison uses shorter architectures. The full model beat both shorter variants on 4/6 reported metrics for V17 and 3/6 for joint.

## Timing and scope

The follow-up used three fresh seeds (841–843) per dataset and rotated solver order. Speed ratios are medians of paired V17 CPU time divided by candidate CPU time. Total training includes pretraining and excludes evaluation.

| Solver | Follow-up ACC | Refinement speed | Total training speed |
| --- | ---: | ---: | ---: |
| V17 | 74.56% | 1.00× | 1.00× |
| V18 fast | 74.71% | 1.39× | 1.32× |
| V18 joint | 73.35% | 1.24× | 1.16× |

On the main splits, fast and joint had total CPU ratios of 0.98× and 1.15×. Concurrent load varied, so benchmark on the target machine before relying on a speedup.

Tests ran in GNU Octave 9.4.0 with single-threaded OpenBLAS. MATLAB remains untested. Public matrices match Table 1 dimensions, but original file hashes and splits are unavailable. The five datasets informed development. We changed initialization and optimization while retaining the objective, and did not rerun competing methods.
