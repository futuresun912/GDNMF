# Training and optimization

[Quick start](../README.md) · [Validation](validation.md) · [Reproduction](../experiments/README.md)

The [objective](../src/gdnmf_objective.m) combines a deep basis chain and a deep feature chain with a shallow reconstruction. GD²NMF also fits labels on observed columns. Only the final nonnegative code H enters k-means. The objective follows Eqs. (7) and (10) of the [paper](https://ijcai.org/proceedings/2023/0499.pdf). We changed the optimizer, initialization and stopping budget.

## V19

1. **Start without labels.** [Pretraining](../src/gdnmf_pretrain.m) uses random factors and the same two-layer initialization as V17. It uses no spectral embedding. Input shape, zero density and column energies determine the warm-up and scaling. The width rule uses the smallest grid value that gives at least K final coordinates. When no grid value suffices, V19 uses the largest available width and still fits K classes.
2. **Preview both chains.** On inputs with at least as many samples as features, a [virtual step](../src/gdnmf_observed_preview.m) changes only the observed columns of H. Correcting both transform gradients on this slice avoids the second V17 lookahead. The probe is never scored. Tall inputs retain the V17 two-way predictor.
3. **Balance observed derivatives.** For a wide or square input, [transfer](../src/gdnmf_balanced_transfer.m) compares the centered, unit-length columns of H and reconstruction residual E. The score for observed sample i and query j is `β cos(H_i,H_j) + 4 cos(E_i,E_j)`. We use β = 16 with the residual filter and 12 with the code filter. These empirical values stay fixed across all splits, shortened chains and freezes. For tall inputs the V17 transfer is unchanged.
4. **Check the actual loss.** Each step forms a feasible proposal, checks its alignment with the gradient and backtracks on the original loss. The readout update has a separate descent check. The three-step budget is a practical choice. Monotonicity of accepted steps alone cannot establish convergence or better clustering.

For step 3, softmax over observed samples gives a matrix of weights with one column per query. Divide each row by its total mass, then normalize the columns again. This single pass limits the influence of frequently selected references. Multiply the centered observed gradients by these weights. No predicted labels or extra penalty enter the objective.

V18 joint added logits derived from proposed changes to the two transforms. Freezing a transform also removed its extra logits. V19 uses the same similarity rule in all four freeze conditions. Once the factors move, their codes and residuals can still diverge. See the [V18 details](https://github.com/futuresun912/GDNMF/blob/f1980d9b1aae0bffaa628ed81da453864a516dec/docs/method.md).

## Memory and reuse

The balanced step works on 256 queries at a time. It stores at most 2²² observed-to-query weights across passes, recomputing larger matrices blockwise. The separate local residual filter can retain a dense kernel for up to 4,096 samples. A mask batch may also hold the initial unnormalized weights. These limits apply to those buffers only.

~~~matlab
setup_gdnmf
o = gdnmf_options(X,K);
o.seed = 7;
a = gdnmf_pretrain(X,o);
[Hs,models] = gdnmf_paper(X,{[],J1,J2},{[],labels1,labels2},K,o,a);
~~~

A supplied cache fixes the start, including its pretraining seed. Rebuild it if the seed, pretraining settings, data, sample order or precision change. Each mask has independent readouts and derivatives. Within a batch, eligible fits reuse the initial residual weights before supervised motion. No memo survives the call.

For a shared k-means start, use `[~,d] = gdnmf_evaluate(H0,[],K,10,123,[],0,true,[],true)`. This draws only center IDs. Pass `d.centers` as the ninth argument to the evaluator for each representation with the same sample order.
