# Tests

All tests run locally without downloaded datasets. From the project root in MATLAB or GNU Octave run

~~~matlab
setup_gdnmf
run_tests
~~~

For just the new solver and evaluation paths, run `test_v19`, `test_kernel_reuse` and `test_centers_only`. They check the dense reference calculation, cached and recomputed blocks, both precisions, label handling, matched steps, mask isolation, RNG restoration and exact center replay.

Run the Python tests from the root in a POSIX shell with Python 3.12.

~~~sh
PYTHONPATH=experiments:experiments/archive python3 -m unittest discover -s tests
~~~

On Windows PowerShell set `$env:PYTHONPATH="experiments;experiments/archive"` and run `python -m unittest discover -s tests`. The study audit also has negative tests for inconsistent logs. See [experiments](../experiments/README.md) for the full benchmarks.
