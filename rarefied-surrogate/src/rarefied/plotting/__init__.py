"""Shared figure style and saving for publication figures.

    from rarefied.plotting import use_style, save
    use_style()
    fig, ax = plt.subplots()
    ...
    save(fig, "docs/figures/campaign_pairplot")   # writes .svg and .png
"""

import os

import matplotlib.pyplot as plt

STYLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rarefied.mplstyle")


def use_style():
    """Apply the project style (rarefied.mplstyle) to matplotlib's global rcParams."""
    plt.style.use(STYLE)


def save(fig, stem, formats=("svg", "png"), dpi=300):
    """Save `fig` as `stem`.svg and `stem`.png (any extension on `stem` is dropped); return the paths."""
    stem = os.path.splitext(stem)[0]
    os.makedirs(os.path.dirname(os.path.abspath(stem)), exist_ok=True)
    paths = []
    for fmt in formats:
        path = "%s.%s" % (stem, fmt)
        fig.savefig(path, format=fmt, dpi=dpi)
        paths.append(path)
    return paths
