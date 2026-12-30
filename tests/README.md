# Tests

Run from the project root. These tests require no downloaded datasets.

~~~matlab
setup_gdnmf
test_v18
test_v17
test_evaluator
test_paired_reuse
~~~

The V18 tests compare the observed-column correction with full differentiation at the virtual iterate. They also check both precisions, frozen factors, cached and streamed responses, label permutation, batch isolation, common steps and loss descent.

Use Python 3.12 for the summary tests. From the root, run the following in a POSIX shell.

~~~sh
PYTHONPATH=experiments:experiments/archive python3 -m unittest discover -s tests
~~~

On Windows PowerShell set `$env:PYTHONPATH="experiments;experiments/archive"` and run `python -m unittest discover -s tests`. Older studies and historical reference inputs live under [experiments/archive](../experiments/archive).
