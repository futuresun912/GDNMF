# GDNMF and GD²NMF

MATLAB and GNU Octave code for **Generalized Discriminative Deep Non-Negative Matrix Factorization Based on Latent Feature and Basis Learning** by Zijian Yang, Zhiwei Li and Lu Sun, IJCAI 2023.

[Paper](https://ijcai.org/proceedings/2023/0499.pdf) · [Original implementation](https://github.com/Gabrielx0098/GD2NMF/tree/36c52295572d95959acab2271d5b31e1c63c833a) · [Method](docs/method.md) · [Experiments](experiments/README.md) · [Tests](tests/README.md)

## Quick start

From the project root, run `demo_gdnmf`. The example generates its own data and compares unsupervised and semi-supervised clustering.

For your own data, use a nonnegative feature matrix `X` with **one sample per column** and a known number of classes `K`. For semi-supervised training supply the indices `J` and only their observed labels in `1:K`.

~~~matlab
setup_gdnmf
o = gdnmf_v17_config(X,K);
o.seed = 7;
[H,model] = gdnmf_paper(X,[],[],K,o);             % Unsupervised
[H,model] = gdnmf_paper(X,J,observedLabels,K,o);  % Semi-supervised
~~~

Cluster the columns of `H`. When full ground truth is available, call `gdnmf_evaluate(H,y,K,10,123,J)` for ACC, NMI and purity. The legacy `GDNMF.m` entry point remains available for older benchmarks.

## Choosing a solver

- `gdnmf_v17_config(X,K)` provides the non-spectral reference.
- `gdnmf_v18_config(X,K,'fast')` limits the first supervised preview to observed columns.
- `gdnmf_v18_config(X,K,'joint')` also uses the changes proposed by both transforms to guide the shared representation.

These solvers preserve the reconstruction and observed-label losses in Eqs. (7) and (10). Initialization and numerical updates differ from the original implementation. See [validation and limitations](docs/validation.md) before interpreting the results.

The implementation lives in [src](src). Earlier studies are in [experiments/archive](experiments/archive). If upgrading from a flat checkout, replace `addpath experiments` with `setup_gdnmf`. The [V17 snapshot](https://github.com/futuresun912/GDNMF/tree/ca242b27b945937d653f0a2b39a31eb3d404f1e9) preserves the previous paths.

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
