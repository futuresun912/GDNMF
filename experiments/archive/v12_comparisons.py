"""Paired summaries by dataset and seed. Ten clustering starts form one observation."""
from statistics import mean, stdev

from v6_summary import SCORES, SHAPES

FIGURE2 = ("P27", "O", "Y")


def figure2_rows(fits, seeds):
    """Separate the Figure 2 panels from additional benchmarks and ACC."""
    for d in SHAPES:
        for metric in ("nmi", "purity", "acc"):
            for version, block in ((11, "control"), (12, "factor")):
                values = [[float(fits[d, block, i, m][metric]) for i in seeds]
                          for m in ("semi", "basis", "feature")]
                full, basis, feature = map(mean, values)
                yield dict(dataset=d, version=version, metric=metric,
                           plotted=int(d in FIGURE2 and metric in ("nmi", "purity")),
                           full=full, basis=basis, feature=feature,
                           margin=full-max(basis, feature),
                           above_both=int(full > max(basis, feature)+1e-12),
                           wins=sum(a > max(x, y)+1e-12 for a, x, y in zip(*values)))


def paired_rows(fits, seeds):
    """Report stability to omitting one dataset and variation across paired splits.

    The mask seed and clustering seed change together. These are descriptive
    ranges on five fixed datasets, without assumptions of independence.
    """
    comparisons = [
        ("joint", "control", "semi"),
        ("joint", "short", "semi"),
        ("joint", "joint", "unsup"),
        ("joint", "joint", "shuffled"),
        ("joint", "joint", "start"),
        ("joint", "joint", "code"),
        ("joint", "joint", "steady"),
        ("sync", "sync11", "semi"),
        ("sync", "sync", "fixed_both"),
        ("factor", "factor", "fixed_both"),
    ]
    for block, reference, other in comparisons:
        for metric in SCORES:
            delta = {(d, i): float(fits[d, block, i, "semi"][metric])
                     - float(fits[d, reference, i, other][metric])
                     for d in SHAPES for i in seeds}
            runs = [mean(delta[d, i] for d in SHAPES) for i in seeds]
            leave_one_out = [mean(v for (d, _), v in delta.items() if d != held)
                             for held in SHAPES]
            yield dict(block=block, reference=reference, other=other, metric=metric,
                       delta=mean(runs), split_sd=stdev(runs), split_min=min(runs),
                       split_max=max(runs), split_wins=sum(x > 1e-12 for x in runs),
                       wins=sum(x > 1e-12 for x in delta.values()),
                       ties=sum(abs(x) <= 1e-12 for x in delta.values()),
                       omit_min=min(leave_one_out), omit_max=max(leave_one_out))
