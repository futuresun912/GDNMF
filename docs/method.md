# Training and model variants

[Quick start](../README.md) · [Validation](validation.md) · [Reproduction](../experiments/README.md)

The [objective](../src/gdnmf_objective.m) combines a deep basis chain and a deep feature chain with a shared shallow reconstruction. The supervised term uses only observed columns. The final nonnegative representation H is the only input to k-means. Both V17 and V18 use the same [label-free pretraining](../src/gdnmf_pretrain.m). No spectral embedding or evaluation labels enter this stage.

## What changes in V18

1. **Observed-column preview.** A virtual step in H uses the supervised derivative at the observed samples. When multiple classes are present we center this direction across coordinates and samples. Only those columns change. For each chain, adding the difference between its new and old gradients on that slice to the original gradient gives the gradient at the virtual point. A block falls back to its original derivative if the proposed direction fails the alignment check. The probe differs from the V17 full-data predictor.
2. **Feedback from the two sides.** Let E denote the reconstruction residual. The left view projects E onto the proposed feasible change in the innermost basis F. The right view projects the reconstruction derivative at the first right preactivation onto the change in its map R. Center and normalize each view by column after removing its row means. Each moving side adds six times the cosine similarity between observed and query columns to the transport logits. This empirical coefficient remains fixed across matrices and seeds. A frozen map has no proposed motion and supplies no view.
3. **Shared update.** The logits mix observed derivatives before the original slope check and backtracking. The [solver](../src/gdnmf_paper.m) still requires the original loss to decrease or stay constant for both the candidate and the readout update. No temporary representation is evaluated. All supervised profiles use the same three-update budget.

The [preview](../src/gdnmf_observed_preview.m) and [response](../src/gdnmf_response.m) are separate. `fast` uses the preview only, `coupled` uses the response only, and `joint` uses both. All three skip the second V17 lookahead. The preview correction is exact up to rounding for its own virtual point. This does not imply identical outputs between versions.

## Cost and reuse

The first response is fixed during one fit. Store at most 2²² additional pairwise values. Above that threshold, retain the narrow views and calculate their inner products in blocks of 256 queries. Local residual filtering inherits V17's separate dense kernel limit of 4096 samples. Choose the fast variant to omit the new response cache. The cost also depends on how many backtracking trials the data require.

For repeated masks with the same seed, feature matrix, column order, precision and pretraining options, reuse the label-free start. Each fit has its own readouts and supervision.

~~~matlab
setup_gdnmf
o = gdnmf_v18_config(X,K,'fast');
a = gdnmf_pretrain(X,o);
[Hs,models] = gdnmf_paper(X,{[],J1,J2},{[],labels1,labels2},K,o,a);
~~~

The [historical notes](HISTORY.md) describe earlier versions using their original paths. See the [archived checkout](https://github.com/futuresun912/GDNMF/tree/ca242b27b945937d653f0a2b39a31eb3d404f1e9) for their exact environments.
