"""Pairplot (scatter matrix) in the project style.

    from rarefied.plotting.pairplot import pairplot
    fig = pairplot(X, [("mach", "Mach number\\n" r"$M_\\infty$", "linear"), ("kn", "Kn", "log"),
                       ("kappa", r"$\\kappa L$", ("symlog", 1.0))])

Off-diagonal panels: scatter of row against column. Diagonal: histogram of that variable, on a hidden twin axis
so the panel's left axis keeps the row's scale; bins are uniform in the axis' own scale. Optional colouring by group. Each variable has one
padded range and one tick locator, shared by its row and column. No gridlines (overriding the style default).
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker


def _set_scale(A, which, scale):
    """Apply scale to axes A's x or y axis, with about 4 major ticks whatever the scale."""
    set_scale, axis = (A.set_xscale, A.xaxis) if which == "x" else (A.set_yscale, A.yaxis)
    if scale == "log":
        set_scale("log")
        axis.set_major_locator(mticker.LogLocator(numticks=3))
    elif isinstance(scale, tuple) and scale[0] == "symlog":
        set_scale("symlog", linthresh=scale[1])          # major ticks set by _symlog_ticks once limits are known
    else:
        axis.set_major_locator(mticker.MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))


def _symlog_ticks(lo, hi, linthresh):
    """0 and the outermost decade inside (lo, hi) on each side, if that side reaches 10 x linthresh."""
    ticks = [0.0]
    if hi >= 10 * linthresh:
        ticks.append(10.0 ** np.floor(np.log10(hi)))
    if -lo >= 10 * linthresh:
        ticks.insert(0, -10.0 ** np.floor(np.log10(-lo)))
    return ticks


def _limits(x, tr):
    """Range of x padded by 4 % in the axis' transformed coordinate."""
    lo, hi = tr.transform([[np.nanmin(x)], [np.nanmax(x)]]).ravel()
    pad = 0.04 * (hi - lo)
    return tuple(tr.inverted().transform([[lo - pad], [hi + pad]]).ravel())


def pairplot(X, params, size=6.5, s=4, alpha=0.8, bins=16, rasterized=False, groups=None, order=None,
             legend=True):
    """X: {key: 1D array}; params: [(key, label, scale)], scale "linear", "log" or ("symlog", linthresh).

    groups: optional 1D array of group labels, one per point. Each group takes the next colour of the style's cycle
    (in `order`, default sorted; groups in `order` with no points keep their colour slot but are left out), points are drawn in a fixed random order so no group hides the others, the
    diagonal shows one step histogram per group, and a legend goes above the grid (legend=False leaves it out, e.g.
    when a figure supplies its own key).
    """
    n = len(params)
    m = len(X[params[0][0]])
    if groups is None:
        groups, order = np.zeros(m, int), [0]
    order = list(order if order is not None else sorted(set(groups)))
    cycle = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    gcol = {g: cycle[k % len(cycle)] for k, g in enumerate(order)}
    groups = np.asarray(groups)
    order = [g for g in order if (groups == g).any()]
    col = np.array([gcol[g] for g in groups])
    draw = np.random.default_rng(0).permutation(m)
    fig, ax = plt.subplots(n, n, figsize=(size, size), squeeze=False)
    lim, tr = {}, {}
    for j, (k, _, scale) in enumerate(params):          # one transform and range per variable
        _set_scale(ax[0, j], "x", scale)
        tr[k] = ax[0, j].xaxis.get_transform()
        lim[k] = _limits(X[k], tr[k])
    for i, (ky, ly, sy) in enumerate(params):
        for j, (kx, lx, sx) in enumerate(params):
            A = ax[i, j]
            A.grid(False)
            _set_scale(A, "x", sx)
            _set_scale(A, "y", sy)
            x = X[kx]
            if i == j:
                t = tr[kx]
                lo, hi = t.transform([[np.nanmin(x)], [np.nanmax(x)]]).ravel()
                edges = t.inverted().transform(np.linspace(lo, hi, bins + 1)[:, None]).ravel()
                H = A.twinx()
                if len(order) == 1:
                    H.hist(x, bins=edges, color=cycle[0], alpha=0.35, edgecolor=cycle[0])
                else:
                    for g in order:
                        H.hist(x[groups == g], bins=edges, histtype="step", color=gcol[g])
                H.set_yticks([])
                H.grid(False)
            else:
                A.scatter(x[draw], X[ky][draw], s=s, c=col[draw], linewidths=0, alpha=alpha, rasterized=rasterized)
            A.set_xlim(*lim[kx])
            A.set_ylim(*lim[ky])
            for axis, k, scale in ((A.xaxis, kx, sx), (A.yaxis, ky, sy)):
                if isinstance(scale, tuple) and scale[0] == "symlog":
                    axis.set_major_locator(mticker.FixedLocator(_symlog_ticks(*lim[k], scale[1])))
            if i == n - 1:
                A.set_xlabel(lx)
            else:
                A.tick_params(labelbottom=False)
            if j == 0:
                A.set_ylabel(ly)
            else:
                A.tick_params(labelleft=False)
    fig.align_ylabels(ax[:, 0])
    fig.align_xlabels(ax[-1, :])
    if len(order) > 1 and legend:
        handles = [plt.Line2D([], [], ls="", marker="o", ms=6, color=gcol[g], label=str(g)) for g in order]
        top = max(A.get_position().y1 for A in ax.ravel())   # just above the grid, not the figure's top margin
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, top + 0.002), ncol=len(order),
                   frameon=False)
    return fig
