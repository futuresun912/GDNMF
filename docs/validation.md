# Validation on five public datasets

[Method](method.md) · [Run the experiments](../experiments/README.md) · [Reference scores](../experiments/archive/paper.csv)

**V19 reached all 30 published GDNMF and GD²NMF means.** Semi-supervised training improved mean ACC by 9.84 percentage points over the common unsupervised model. V17 had the highest semi-supervised ACC. Joint updates usually reduced the objective more than either side alone, with mixed effects on clustering.

## Comparison with Table 2

Each cell gives **V19** / the corresponding [paper](https://www.ijcai.org/proceedings/2023/0499.pdf) score in percent. The benchmark uses six splits per dataset and ten k-means++ starts per fit.

| Dataset | Model | ACC | NMI | Purity |
| --- | --- | ---: | ---: | ---: |
| COIL20 | GDNMF | **66.31** / 63.13 | **77.36** / 74.81 | **68.46** / 65.21 |
| COIL20 | GD²NMF | **83.91** / 75.35 | **87.59** / 81.73 | **85.03** / 67.01 |
| ARface | GDNMF | **64.87** / 46.09 | **82.96** / 69.55 | **67.72** / 47.53 |
| ARface | GD²NMF | **72.30** / 48.28 | **86.30** / 71.78 | **74.50** / 45.12 |
| CMUPIE | GDNMF | **95.57** / 82.25 | **98.32** / 96.11 | **96.12** / 89.67 |
| CMUPIE | GD²NMF | **96.59** / 85.85 | **98.90** / 95.84 | **97.09** / 83.67 |
| Yale | GDNMF | **50.01** / 44.85 | **55.06** / 48.86 | **51.17** / 46.67 |
| Yale | GD²NMF | **52.63** / 50.91 | **57.61** / 55.30 | **53.98** / 50.91 |
| Caltech101-20 | GDNMF | **45.40** / 43.49 | **52.49** / 44.60 | **70.27** / 67.46 |
| Caltech101-20 | GD²NMF | **65.95** / 46.55 | **66.93** / 52.15 | **79.04** / 69.54 |

Of the 180 individual split scores, 178 reached their targets. The two misses were Yale semi-supervised ACC and NMI. Against the highest published *other* method in each category, V19 exceeded 26/30 values. The four misses were ACC and NMI on COIL20 in both settings. This is a numerical comparison across studies. We did not rerun the competitors.

## Paired comparisons

| Solver | ACC | NMI | Purity | ACC on unlabeled samples |
| --- | ---: | ---: | ---: | ---: |
| Unsupervised | 64.43% | 73.24% | 70.75% | 64.61% |
| V17 | 74.56% | 79.47% | 78.11% | 73.57% |
| V18 fast | 74.17% | 79.41% | 78.11% | 73.24% |
| V19 | 74.28% | 79.46% | 77.93% | 73.27% |

V19 improved unlabeled ACC by 8.66 percentage points over unsupervised training (95% paired interval +8.04 to +9.27). Shuffling the observed labels on the first three splits per dataset lowered ACC in all 15 pairs, by 17.29 points on average. The results support the contribution of observed supervision.

Compared with V17, V19 changed ACC by −0.29 points (−0.81 to +0.18). It gained 0.84 points on ARface and lost 1.73 points on COIL20. Compared with V18 fast, it gained 0.10 points (−0.35 to +0.57). Neither comparison establishes a general accuracy gain.

## What do the two sides contribute?

**Architecture.** On the six NMI and purity comparisons corresponding to Figure 2, the full model exceeded both shortened architectures on 3/6 means. It won on both metrics for CMUPIE and on purity for Yale. It fell short on Yale NMI and both COIL20 metrics.

**Updates.** We kept the architecture and initial factors fixed. We replayed the same three accepted step sizes while freezing each side, both sides or neither. The stronger single side is selected independently for each split and metric. This is a stringent retrospective comparison. The steps can be smaller than in the main experiment.

| Joint update relative to the stronger single side | Wins | Mean difference in points | 95% paired interval |
| --- | ---: | ---: | ---: |
| Relative loss reduction | 12/15 | +1.038 | +0.959 to +1.120 |
| ACC with ordinary k-means++ | 7/15 | −0.305 | −0.578 to −0.032 |
| ACC with shared starting sample IDs | 9/15 | −0.001 | −0.210 to +0.188 |

The shared IDs come from the initial label-free representation. Reusing them across each quartet removes variation in which samples seed k-means. The results do not establish a consistent clustering advantage for updating both sides.

## Cost and scope

**Single-fit training speed was sensitive to run order and load.** We measured paired CPU time including pretraining and excluding evaluation. The table shows the median of reference time divided by V19 time. A ratio above one favors V19.

| Run | Splits | V17 / V19 | V18 fast / V19 |
| --- | ---: | ---: | ---: |
| Five concurrent dataset jobs, rotating order | 30 | 1.22× | 1.00× |
| First three seeds, same jobs | 15 | 1.26× | 0.99× |
| First three seeds, one process, reverse order | 15 | 0.92× | 1.02× |

All 45 rerun fits matched the recorded initial and final losses and step counts. The timing reversal makes a general speed claim unwarranted. For accuracy on these benchmarks, start with V17.

**Batch reuse.** On COIL20 we compared the previous checkout and the corrected implementation using unchanged V17 and V18 fast profiles. Six paired batches of two 10% masks each reproduced all representations and model fields exactly. Median CPU speed was 1.17× including pretraining. This small measurement applies to repeated masks and remains sensitive to load.

**Center selection.** Drawing just the shared starting IDs skipped unused clustering and scoring. All 2,430 IDs matched on five datasets at seed 801. The median CPU speed ratio of 2.48× covers only this selection step.

- We used known class counts and 10% randomly observed labels rounded up. All features participated in training. Unlabeled ACC uses a separate cluster matching on the complement of the observed mask.
- Development used earlier seeds on the same five datasets. The main study used 901–906, with controls on 901–903. Each split contributes one mean over ten starts. Intervals use 5,000 paired resamples within each fixed dataset. They do not describe uncertainty across new datasets.
- We checked 225 fits and 60 shared-center evaluations in GNU Octave 9.4.0 with single-threaded OpenBLAS. MATLAB remains untested. The public inputs match Table 1 dimensions. The original file hashes and splits are unknown. Updated numerical rules preserve the objectives but change the optimization trajectory.
- See the [V18 study](https://github.com/futuresun912/GDNMF/blob/f1980d9b1aae0bffaa628ed81da453864a516dec/docs/validation.md) for prior comparisons on different splits.
