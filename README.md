# GDNMF and GD²NMF

MATLAB and GNU Octave code for **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning** by Zijian Yang, Zhiwei Li and Lu Sun, IJCAI 2023.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [Original implementation](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a) · [Method](docs/method.md) · [Experiments](experiments/README.md) · [Tests](tests/README.md)

## Quick start

Run `demo_gdnmf` from the project root in MATLAB or GNU Octave. It generates a small dataset and fits both models without downloading anything.

For your own data, put one sample per column of a dense nonnegative matrix `X`. Supply the number of classes `K`. Semi-supervised training takes distinct column indices `J` and their corresponding observed labels in `1:K`.

~~~matlab
setup_gdnmf
o = gdnmf_options(X,K);
o.seed = 7;
a = gdnmf_pretrain(X,o);                             % Label-free start
H0 = gdnmf_paper(X,[],[],K,o,a);                     % GDNMF
[H,model] = gdnmf_paper(X,J,observedLabels,K,o,a);   % GD²NMF
~~~

Cluster the columns of `H`. If you have ground truth for evaluation, `[scores,details] = gdnmf_evaluate(H,y,K,10,123,J)` returns ACC, NMI and purity averaged over ten starts. Use `mean(details.unlabeled,1)` for the remaining samples.

## Which version should I use?

- **V19** · `gdnmf_options(X,K)` uses random nonnegative initialization and a short joint optimization. It balances the influence of labeled samples on wide inputs and retains V17 on tall inputs.
- **V17** · `gdnmf_v17_config(X,K)` uses a second lookahead in the optimizer. See the [paired comparison and limitations](docs/validation.md) for the accuracy and runtime trade-off.
- **Earlier versions** · [V18](https://github.com/futuresun912/GDNMF/tree/f1980d9b1aae0bffaa628ed81da453864a516dec) and [older experiments](experiments/archive) remain available. The legacy `GDNMF.m` benchmark expects full evaluation labels.

The solvers keep the reconstruction and observed-label objectives in Eqs. (7) and (10). The initialization and update rules differ from the original implementation. See [how the solver works](docs/method.md) and [how to reproduce the results](experiments/README.md).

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
