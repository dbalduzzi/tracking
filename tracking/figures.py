"""The paper's figures from the experiments' results: Experiment 1's frame over training and attention by age
(`frame_over_training`, `attention_by_age`) and its attention against knowing (`attention_knowing`), weighing
or selecting (Experiments 1 and 4, `weigh_select`), in-context regression (Experiment 3, `icl_frame`) and the
two-hop chain (Experiment 8, `through_around`). Each experiment module gathers the data and calls one of these;
every figure is written as PDF and PNG. The schematic figures are in schematics.py.

Every figure, schematics included, is drawn at the paper's printed width (`WIDTH`, the JMLR text width) in the
shared style of jacframe/style.py (its palette and Computer Modern type), with the type sizes below, so that it
prints at 1:1 and its type at 7.5 to 10 pt."""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from jacframe import style  # noqa: E402

WIDTH = 6.0  # inches: the text width of the paper's layout (jmlr2e, 6.0 in), for figures set at \textwidth
SIZE = 8.5  # labels and titles, in points at print size
TICK = 8.0  # tick labels, legends and annotations
SMALL = 7.5  # the floor, for the odd secondary note
LETTER = 10.0  # panel letters, bold

BLUE, OCHRE, TEAL, INK, GREY = style.BLUE, style.OCHRE, style.TEAL, style.INK, style.GREY
LIGHT, BAND, BLUES = style.LIGHT, style.BAND, style.BLUES


def use_style():
    """Apply the shared style (jacframe/style.py) with this paper's type sizes."""
    style.use()
    plt.rcParams.update({"font.size": SIZE, "axes.titlesize": SIZE, "axes.labelsize": SIZE,
                         "xtick.labelsize": TICK, "ytick.labelsize": TICK, "legend.fontsize": TICK})


def panel(ax, letter, title="", dx=0.0, pad=4.0, gap=11.0):
    """A panel's head: its bold letter at the axes' top left, moved dx points left (to stand over the tick
    labels), and a short normal-weight title gap points after it."""
    at = dict(xycoords="axes fraction", textcoords="offset points", va="baseline", ha="left")
    ax.annotate(rf"$\mathbf{{{letter}}}$", (0, 1), xytext=(-dx, pad), fontsize=LETTER, **at)
    if title:
        ax.annotate(title, (0, 1), xytext=(-dx + gap, pad), fontsize=SIZE, **at)


def fig_panel(fig, x, y, letter, title="", gap=11.0):
    """A panel's head placed in figure coordinates (x, y the letter's baseline)."""
    fig.text(x, y, rf"$\mathbf{{{letter}}}$", fontsize=LETTER, va="baseline", ha="left")
    if title:
        fig.text(x + gap / (fig.get_figwidth() * 72.0), y, title, fontsize=SIZE, va="baseline", ha="left")


def save(fig, path, dpi=300):
    """Write the figure as path (its extension sets the format) and as PNG beside it, at its drawn size (no
    cropping, so that a figure drawn at WIDTH prints at 1:1)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.savefig(path, dpi=dpi)
    root, ext = os.path.splitext(path)
    if ext != ".png":
        fig.savefig(root + ".png", dpi=200)
    plt.close(fig)


def _legend_below(fig, handles, labels, y, ncol):
    """A legend centred under the panels, its top at height y (figure fraction)."""
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, y), ncol=ncol, fontsize=TICK,
               handlelength=1.8, columnspacing=1.4, handletextpad=0.4)


# Experiment 1's two figures share their columns, so that the two images stack aligned in the paper
_E1_COLUMNS = dict(left=0.085, right=0.975, wspace=0.2)


def _log_steps(ax):
    """A training-step axis, log scale, ticks at 10^0, 10^2, 10^4."""
    ax.set_xscale("log")
    ax.set_xticks([1, 1e2, 1e4])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def frame_over_training(panels, path, ylim_dev=(1e-8, 1e0)):
    """Experiment 1's figure, top (and the form of the in-context regression's): per panel, thin strips of
    the deviation from the mixing lemma's form over training, and below them the induction score, the gain
    (attention on the newest continuation) and κ of the head's centre through its value map against the
    optimal held value's, with κ of its attended average as a thin line. panels: (title, [rows per seed]),
    each row a dict with step, dev, a, ind, kc, ko and optionally kd (the attended average's κ)."""
    with plt.rc_context():
        use_style()
        _frame_over_training(panels, path, ylim_dev)


def _frame_over_training(panels, path, ylim_dev):
    fig, ax = plt.subplots(2, len(panels), figsize=(WIDTH, 3.25), sharex="col", squeeze=False,
                           gridspec_kw=dict(height_ratios=[1, 2.6], hspace=0.1))
    fig.subplots_adjust(top=0.905, bottom=0.335, **_E1_COLUMNS)
    for j, (title, runs) in enumerate(panels):
        top, bot = ax[0, j], ax[1, j]
        for i, rows in enumerate(runs):
            st = [r["step"] for r in rows]
            lab = i == 0
            top.plot(st, [r["dev"] for r in rows], "-", color=GREY, lw=0.7)
            bot.plot(st, [r["ind"] for r in rows], "-", color=TEAL, lw=1.0,
                     label="induction score" if lab else None)
            bot.plot(st, [r["a"] for r in rows], "--", color=OCHRE, lw=0.9,
                     label="gain: attention on the newest continuation" if lab else None)
            bot.plot(st, [np.nan if r["kc"] is None else r["kc"] for r in rows], "-", color=BLUE, lw=1.3,
                     label=r"$\kappa$, the head's centre (through its value map)" if lab else None)
            if any("kd" in r for r in rows):
                bot.plot(st, [np.nan if r.get("kd") is None else r["kd"] for r in rows], "-.", color=BLUE,
                         lw=0.6, label=r"$\kappa$, its attended average" if lab else None)
            if lab:
                bot.plot(st, [np.nan if r["ko"] is None else r["ko"] for r in rows], ":", color=GREY, lw=1.1,
                         label=r"$\kappa$, optimal held value")
        top.set_yscale("log")
        top.set_ylim(*ylim_dev)
        top.set_yticks([1e-8, 1e-4, 1e0])
        top.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        top.set_title(title.replace(", ", ",\n"), loc="center", fontsize=SIZE, linespacing=1.0, pad=4)
        bot.set_ylim(-0.05, 1.05)
        bot.set_yticks([0, 0.5, 1])
        _log_steps(bot)
        for p in (top, bot):
            p.grid(color=LIGHT, lw=0.4, alpha=0.6)
        if j:
            top.tick_params(labelleft=False)
            bot.tick_params(labelleft=False)
    ax[0, 0].set_ylabel("deviation")
    ax[1, 0].set_ylabel(r"score, gain, $\kappa$")
    fig.text(0.5 * (_E1_COLUMNS["left"] + _E1_COLUMNS["right"]), 0.225, "training step (0 at 1)",
             ha="center", va="baseline", fontsize=SIZE)
    h, l = ax[1, 0].get_legend_handles_labels()
    _legend_below(fig, h, l, 0.19, ncol=2)
    save(fig, path)


def attention_by_age(data, path):
    """Experiment 1's figure, bottom: per rule, the induction head's attention by age (six earlier
    continuations), attention-only (blue) and with multilayer perceptrons (ochre), against the optimal linear
    coefficients (dashed). data: (title, {arch: attention by age}, optimal coefficients)."""
    with plt.rc_context():
        use_style()
        _attention_by_age(data, path)


def _attention_by_age(data, path):
    fig, axes = plt.subplots(1, len(data), figsize=(WIDTH, 1.95), sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(top=0.88, bottom=0.38, **_E1_COLUMNS)
    for ax, (title, curves, op) in zip(axes, data):
        if op is not None and len(op):
            if min(op) > -1e-3:
                ax.plot(range(1, 7), op, "--", color=GREY, lw=1.0, label="optimal linear coefficients")
            else:
                ax.plot(range(1, 7), np.clip(op, -0.02, None), "--", color=GREY, lw=1.0)
                ax.text(6.2, 0.55, "optimal on the\nnewest: $%.1f$,\noff the axis" % min(op), fontsize=SMALL,
                        color=GREY, ha="right", va="top", linespacing=1.0)
        for a, col in (("attn", BLUE), ("mlp", OCHRE)):
            if a in curves:
                ax.plot(range(1, 7), curves[a], "o-", color=col, lw=1.2, ms=3,
                        label="induction head, " + ("attention-only" if a == "attn" else "with MLPs"))
        ax.set_title(title, loc="center", fontsize=SIZE, pad=3)
        ax.set_xticks(range(1, 7))
        ax.set_ylim(-0.02, 0.55)
        ax.set_yticks([0, 0.2, 0.4])
        ax.grid(color=LIGHT, lw=0.4, alpha=0.6)
    axes[0].set_ylabel("share of attention")
    fig.text(0.5 * (_E1_COLUMNS["left"] + _E1_COLUMNS["right"]), 0.2, "age (occurrences)",
             ha="center", va="baseline", fontsize=SIZE)
    h, l = [], []
    for ax in axes:
        for hh, ll in zip(*ax.get_legend_handles_labels()):
            if ll not in l:
                h.append(hh)
                l.append(ll)
    order = sorted(range(len(l)), key=lambda i: l[i].startswith("optimal"))
    _legend_below(fig, [h[i] for i in order], [l[i] for i in order], 0.15, ncol=3)
    save(fig, path)


def weigh_select(groups, path, prefix=None):
    """Weighing or selecting (Experiments 1, 4 and 6): (a) per group, the share of heads whose centre tracks
    (κ > 0.5), for heads that weigh (blue) and heads that select (ochre), with counts; where a group also has
    the attended average (Experiments 1 and 6), its share as a black tick. groups: (label, [(weighs, tracks)]
    or [(weighs, tracks, tracks_decoded)]), labels "family, condition". (b) Pretrained models on ordinary
    text, at the token before a repeated name: each head's κ against its share of sites weighing, induction
    heads teal, the others light grey, a marker shape per model. prefix: {model: [(share weighing, κ clipped
    to [−1, 1], induction)]} (exp1_prefix.heads); without it, panel (a) alone. With more than seven groups
    (the two-hop groups added) panel (a) takes more of the width, the families are set apart and the counts
    are stacked (tracking over all), so that they stay apart at print size."""
    with plt.rc_context():
        use_style()
        _weigh_select(groups, path, prefix)


_PREFIX_MARKERS = ("o", "s", "^")  # one per model, in exp1_prefix.MODELS' order
LABEL_GAP, FAMILY_GAP = 2.5, 6.0  # with more than seven groups: points between condition labels, and more
# between families


def _condition_label(label):
    """A group's condition as drawn under it ("family, condition" labels), its longer phrases wrapped."""
    condition = label.replace("\n", " ").split(", ", 1)[1]
    return _WRAP.get(condition, condition)


def _spaced_positions(ax, labels):
    """The groups' x positions, in points along panel (a), each label LABEL_GAP from the next (FAMILY_GAP more
    between families) and every group at least wide enough for its two bars' stacked counts; the spacing is
    then stretched to fill the axes. Returns the positions and the unit (points per group, the least step), in
    which the bars' widths are given."""
    fig = ax.figure
    renderer = fig.canvas.get_renderer()
    widths = []
    for lab in labels:
        t = fig.text(0, 0, _condition_label(lab), fontsize=TICK, linespacing=1.0)
        widths.append(t.get_window_extent(renderer).width * 72.0 / fig.dpi)
        t.remove()
    families = [lab.replace("\n", " ").split(", ", 1)[0] for lab in labels]
    least = 26.0  # points: two bars and their counts (three digits stacked, 7.5 pt)
    steps = [max(least, (widths[i] + widths[i + 1]) / 2 + LABEL_GAP)
             + (FAMILY_GAP if families[i] != families[i + 1] else 0.0) for i in range(len(labels) - 1)]
    xs = np.concatenate([[0.0], np.cumsum(steps)])
    ends = (max(widths[0] / 2, least / 2) + 2, max(widths[-1] / 2, least / 2) + 2)
    width = ax.get_position().width * fig.get_figwidth() * 72.0
    need = xs[-1] + sum(ends)
    if need > width:
        print(f"weigh_select: the labels need {need:.0f} pt, panel (a) has {width:.0f}")
    stretch = width / need
    xs = (xs + ends[0]) * stretch
    ax.set_xlim(0, width)
    return xs, float(np.min(np.diff(xs)))


def _weigh_select(groups, path, prefix=None):
    crowded = len(groups) > 7  # the two-hop groups added: panel (a) wider, its groups spaced by their labels
    if prefix is None:
        fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
        fig.subplots_adjust(left=0.1, right=0.995, top=0.97, bottom=0.25)
    elif crowded:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.6),
                                     gridspec_kw=dict(width_ratios=[4.2, 1], wspace=0.17))
        fig.subplots_adjust(left=0.088, right=0.982, top=0.905, bottom=0.225)
    else:
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.45),
                                     gridspec_kw=dict(width_ratios=[3.1, 1], wspace=0.24))
        fig.subplots_adjust(left=0.083, right=0.975, top=0.9, bottom=0.235)
    wd = 0.38 if prefix is None else 0.48  # narrower groups: the counts kept apart
    xs, unit = np.arange(len(groups)), 1.0
    if crowded:
        xs, unit = _spaced_positions(ax, [g[0] for g in groups])
    wd *= unit
    for gi, (lab, units) in enumerate(groups):
        for k, (w, col, name) in enumerate(((True, BLUE, "heads that weigh"),
                                            (False, OCHRE, "heads that select"))):
            sub = [u[1] for u in units if u[0] == w]
            n, t = len(sub), sum(sub)
            x = xs[gi] + (k - 0.5) * wd
            if n:
                ax.bar(x, t / n, wd * 0.9, color=col, label=name)
            decoded = [u[2] for u in units if u[0] == w and len(u) > 2 and u[2] is not None]
            if decoded:
                ax.plot([x - 0.45 * wd, x + 0.45 * wd], [sum(decoded) / len(decoded)] * 2, "-", color=INK,
                        lw=1.2, solid_capstyle="butt", label="attended average")
            top = max(t / n if n else 0, sum(decoded) / len(decoded) if decoded else 0)
            if crowded:  # stacked: the count that tracks over all, narrow enough for ten groups
                ax.annotate(rf"$\dfrac{{{t}}}{{{n}}}$", (x, top), xytext=(0, 1.5), textcoords="offset points",
                            ha="center", va="bottom", fontsize=SMALL)
            else:
                ax.text(x, top + 0.02, f"{t}/{n}", ha="center", va="bottom", fontsize=SMALL)
    ax.set_xticks(xs)
    if prefix is None:
        ax.set_xticklabels([g[0] if "\n" in g[0] else g[0].replace(", ", ",\n") for g in groups],
                           linespacing=1.0)
    else:
        _two_level_labels(ax, [g[0] for g in groups], xs, unit)
    ax.tick_params(axis="x", length=0, pad=3)
    if not crowded:
        ax.set_xlim(-0.55, len(groups) - 0.45)
    ax.set_ylabel("share whose centre\ntracks ($\\kappa>0.5$)")
    ax.set_ylim(0, 1.19 if crowded else 1.1)
    ax.set_yticks([0, 0.5, 1])
    ax.grid(axis="y", color=LIGHT, lw=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    seen = {}
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        seen.setdefault(ll, hh)
    keys = [k for k in ("heads that weigh", "heads that select", "attended average") if k in seen]
    ax.legend([seen[k] for k in keys], keys, loc="upper left", bbox_to_anchor=(0.0, 1.0))
    if prefix is not None:
        panel(ax, "a", "small networks", dx=30 if not crowded else 27)
        _prefix_panel(bx, prefix, narrow=crowded)
    save(fig, path)


RULE = 29.0  # points below the axis: the rule over each family's name, under the conditions' labels


_WRAP = {"just after phase change": "just after\nphase\nchange", "end of training": "end of\ntraining",
         "single statements": "one\ncopy", "repeated statements": "three\ncopies"}
"""Conditions drawn on more lines, or in fewer words (the two-hop networks: each statement once, or three
times with noise)."""


def _two_level_labels(ax, labels, xs=None, unit=1.0):
    """Group labels "family, condition" (or "family,\ncondition") as the condition under each group, its
    longer phrases on two lines, and the family once under its run of groups, under a thin rule. xs: the
    groups' positions (default 0, 1, ...), unit apart."""
    xs = np.arange(len(labels)) if xs is None else np.asarray(xs, float)
    pairs = [lab.replace("\n", " ").split(", ", 1) for lab in labels]
    pairs = [({"sources": "streams"}.get(f, f), c) for f, c in pairs]  # the paper's term
    ax.set_xticklabels([_WRAP.get(c, c) for _, c in pairs], linespacing=1.0)
    runs = []
    for i, (family, _) in enumerate(pairs):
        if runs and runs[-1][0] == family:
            runs[-1][2] = i
        else:
            runs.append([family, i, i])
    below = matplotlib.transforms.offset_copy(ax.get_xaxis_transform(), fig=ax.figure, y=-RULE, units="points")
    for family, i0, i1 in runs:
        ax.add_line(matplotlib.lines.Line2D([xs[i0] - 0.4 * unit, xs[i1] + 0.4 * unit], [0, 0], lw=0.6, color=GREY,
                                            clip_on=False, transform=below))
        ax.annotate(family, ((xs[i0] + xs[i1]) / 2, 0), xycoords=("data", "axes fraction"),
                    xytext=(0, -RULE - 2), textcoords="offset points", ha="center", va="top", fontsize=SIZE,
                    annotation_clip=False)


def _prefix_panel(bx, prefix, narrow=False):
    """Panel (b) of weigh_select: each pretrained head's κ against its share of sites weighing (narrow: its
    axis label on two lines)."""
    bx.axhline(0.5, color=GREY, lw=0.6, ls="--", zorder=1)
    bx.axvline(0.5, color=GREY, lw=0.6, ls="--", zorder=1)
    handles = []
    for (model, pts), marker in zip(prefix.items(), _PREFIX_MARKERS):
        other = [p for p in pts if not p[2]]
        ind = [p for p in pts if p[2]]
        bx.scatter([p[0] for p in other], [p[1] for p in other], marker=marker, s=7, color=LIGHT, lw=0,
                   zorder=2, clip_on=False)
        handles.append(bx.scatter([p[0] for p in ind], [p[1] for p in ind], marker=marker, s=18, color=TEAL,
                                  edgecolors="white", linewidths=0.3, zorder=3, clip_on=False, label=model))
    handles.append(bx.scatter([], [], marker="o", s=7, color=LIGHT, lw=0, label="other heads"))
    bx.set_xlim(0, 1)
    bx.set_ylim(-1.04, 1.1)  # headroom for the title, as in (a)
    bx.set_xticks([0, 0.5, 1])
    bx.set_yticks([-1, -0.5, 0, 0.5, 1])
    bx.set_xlabel("share of sites\nweighing" if narrow else "share of sites weighing", linespacing=1.0)
    bx.set_ylabel(r"$\kappa$ of the centre", labelpad=0)
    bx.legend(handles=handles, loc="lower right", handletextpad=0.05, labelspacing=0.1, borderaxespad=0.15,
              fontsize=SMALL, frameon=True, framealpha=1, edgecolor="none", borderpad=0.2,
              markerscale=0.8)  # the empty quadrant: κ < 0, weighing; a white box over the dashed line
    panel(bx, "b", "ordinary text", dx=22)


def icl_frame(panels, path):
    """In-context regression (Experiment 3): per architecture, thin strips of the largest deviation of any
    head's output from the mixing form over training, and below them the split, the fit and each first-layer
    head's κ (clipped at −0.5) against the optimal predictor's (1). panels: (title, [per seed: dict(x, dev,
    split, fit, kappas)])."""
    with plt.rc_context():
        use_style()
        _icl_frame(panels, path)


def _icl_frame(panels, path):
    fig, ax = plt.subplots(2, len(panels), figsize=(WIDTH, 3.0), sharex="col", squeeze=False,
                           gridspec_kw=dict(height_ratios=[1, 2.6], hspace=0.1))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.93, bottom=0.27, wspace=0.08)
    for j, (title, seeds) in enumerate(panels):
        top, bot = ax[0, j], ax[1, j]
        for s, d in enumerate(seeds):
            lab = s == 0
            top.plot(d["x"], d["dev"], "-", color=GREY, lw=0.7)
            for i, (n, k) in enumerate(sorted(d["kappas"].items())):
                bot.plot(d["x"], k, "-", color=TEAL, lw=0.6, alpha=0.8,
                         label=r"$\kappa$, a first-layer head's centre" if (lab and i == 0) else None)
            bot.plot(d["x"], d["split"], "-", color=BLUE, lw=1.3,
                     label="split: attention follows the signed gains" if lab else None)
            bot.plot(d["x"], d["fit"], "--", color=OCHRE, lw=1.3,
                     label="fit: optimal error / network error" if lab else None)
        bot.axhline(1.0, ls=":", color=GREY, lw=1.1, label=r"$\kappa$, the optimal predictor")
        top.set_yscale("log")
        top.set_ylim(1e-17, 1e0)
        top.set_yticks([1e-16, 1e-8, 1e0])
        top.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        top.set_title(title, loc="center", fontsize=SIZE, pad=3)
        bot.set_ylim(-0.55, 1.05)
        bot.set_yticks([-0.5, 0, 0.5, 1])
        _log_steps(bot)
        for p in (top, bot):
            p.grid(color=LIGHT, lw=0.4, alpha=0.6)
        if j:
            top.tick_params(labelleft=False)
            bot.tick_params(labelleft=False)
    ax[0, 0].set_ylabel("deviation")
    ax[1, 0].set_ylabel(r"split, fit, $\kappa$")
    fig.text(0.535, 0.155, "training step (0 at 1)", ha="center", va="baseline", fontsize=SIZE)
    h, l = ax[1, 0].get_legend_handles_labels()
    order = [1, 2, 0, 3] if len(l) == 4 else list(range(len(l)))
    _legend_below(fig, [h[i] for i in order], [l[i] for i in order], 0.13, ncol=2)
    save(fig, path)


def through_around(data, path):
    """Experiment 8: per kind of network, two-hop accuracy; how often the answer follows the intermediate moved
    alone; how often it follows the shortcut moved alone; two-hop accuracy recombined. Bars, the mean over
    seeds; dots, seeds; blue, trained with the statements alone; ochre, with shortcut statements. The kinds
    are abbreviated (C: chain, S: shortcut, H3: three hops; the number of layers; +M with multilayer
    perceptrons), as the paper's caption gives them.
    data: (label, shortcut, {metric: [per seed]})."""
    with plt.rc_context():
        use_style()
        _through_around(data, path)


def _through_around(data, path):
    metrics = [("acc2", "two-hop accuracy"), ("b_follow", "follows the intermediate (B→C moved alone)"),
               ("c_follow_sc", "follows the shortcut (A→C shortcut moved alone)"),
               ("recomb", "two-hop accuracy, recombined (unseen graphs)")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 3.5), sharey=True)
    fig.subplots_adjust(left=0.09, right=0.995, top=0.93, bottom=0.08, wspace=0.08, hspace=0.42)
    for (m, title), a in zip(metrics, axes.ravel()):
        for i, (label, shortcut, vals) in enumerate(data):
            vs = [v for v in vals[m] if v is not None]
            if not vs:
                a.text(i, 0.03, "n/a", ha="center", fontsize=SMALL, color=GREY)
                continue
            col = OCHRE if shortcut else BLUE
            a.bar(i, np.mean(vs), width=0.66, color=style.tint(col, 0.35), edgecolor=col, lw=0.8)
            a.scatter([i] * len(vs), vs, s=10, color=col, edgecolors="white", linewidths=0.4, zorder=3)
        a.set_xticks(range(len(data)))
        a.set_xlim(-0.6, len(data) - 0.4)
        a.set_xticklabels([_TWOHOP_SHORT.get(d[0], d[0]) for d in data])
        a.tick_params(axis="x", length=0)
        a.set_title(title.replace("→", r"$\to$"), loc="left", fontsize=SIZE, pad=4)
        a.set_ylim(0, 1.05)
        a.set_yticks([0, 0.5, 1])
        a.grid(axis="y", color=LIGHT, lw=0.4, alpha=0.6)
        a.set_axisbelow(True)
    for a in axes[:, 0]:
        a.set_ylabel("share of items")
    save(fig, path)


_TWOHOP_SHORT = {"chain, 2 layers": "C2", "chain, 3 layers": "C3", "chain, 3 + MLP": "C3+M",
                 "chain, 4 layers": "C4", "3 hops, 4 layers": "H3", "shortcut, 2 layers": "S2",
                 "shortcut, 3 layers": "S3", "shortcut, 3 + MLP": "S3+M"}
"""Experiment 8's figure: its abbreviations of the kinds of network (exp8_twohop.FAMILIES's labels)."""


def attention_knowing(groups, network, path):
    """Experiment 1, attention against knowing: (a) heads by their induction score and κ of their centre,
    measured through the value map; heads whose frame is off the cause sit in the strip below the axis; (b) κ
    of the network's prediction (solid) and of the induction head's attended average (dashed), intact and with
    the value maps made blind to identity.
    groups: {name: [(induction score, κ or None)]}; network: {rule: dict(net=[[3 values per network]],
    dec=[[3 values per network]])}."""
    with plt.rc_context():
        use_style()
        _attention_knowing(groups, network, path)


def _attention_knowing(groups, network, path):
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 2.9),
                                 gridspec_kw=dict(width_ratios=[1.75, 1], wspace=0.3))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.905, bottom=0.39)
    low, strip = -1.0, -1.32  # κ clipped at low; the strip for heads whose frame is off the cause
    ax.axhspan(-1.45, -1.17, color=BAND, lw=0, zorder=0)
    ax.axhline(0.5, color=LIGHT, lw=0.6, zorder=1)
    ax.axvline(0.5, color=LIGHT, lw=0.6, zorder=1)
    ax.axhline(0, color=LIGHT, lw=0.4, ls=":", zorder=1)
    marks = [("own", "induction head, own rule", dict(marker="o", color=BLUE, s=18)),
             ("norepeat", "the same, on the rule without repeats", dict(marker="s", color=OCHRE, s=16)),
             ("blind", "the same, value map blind to identity", dict(marker="x", color=INK, s=20, lw=0.8)),
             ("shared", "shared world, first layer, trained", dict(marker="^", color=TEAL, s=20)),
             ("shared0", "shared world, first layer, untrained",
              dict(marker="^", facecolors="none", edgecolors=TEAL, s=20, lw=0.7))]
    for key, label, kw in marks:
        pts = groups[key]
        xs = [p[0] for p in pts]
        ys = [strip if p[1] is None else max(p[1], low) for p in pts]
        if kw.get("marker") != "x" and "edgecolors" not in kw:
            kw = dict(kw, edgecolors="white", linewidths=0.3)
        ax.scatter(xs, ys, label=label, zorder=3, clip_on=False, **kw)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(-1.45, 1.08)
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("induction score")
    ax.set_ylabel(r"$\kappa$ of the centre")
    ax.text(0.02, strip, "frame off the cause", fontsize=SMALL, color=GREY, va="center")
    ax.text(-0.012, strip, "n/a", transform=ax.get_yaxis_transform(), ha="right", va="center",
            fontsize=TICK, color=GREY)  # the band is not a value of κ
    for x, y, text in ((0.52, 1.04, "induction pattern,\ntracks"),
                       (0.52, 0.12, "induction pattern,\ndoes not track"),
                       (0.2, 1.04, "no induction\npattern, tracks")):
        ax.text(x, y, text, fontsize=SMALL, color=GREY, ha="left", va="top", linespacing=1.0)
    panel(ax, "a", "attention against knowing, head by head", dx=22)
    xs = np.arange(3)
    for rule, colour in zip(network, BLUES):
        net, dec = np.array(network[rule]["net"], float), np.array(network[rule]["dec"], float)
        for row in net:
            bx.plot(xs, row, color=colour, lw=0.5, alpha=0.6)
        bx.plot(xs, net.mean(0), color=colour, lw=1.4, marker="o", ms=3, label=rule)
        bx.plot(xs, dec.mean(0), color=colour, lw=1.0, ls="--")
    bx.plot([], [], color=GREY, lw=1.0, ls="--", label="attended average")
    bx.set_xticks(xs, ["intact", "induction\nhead", "every\ninduction\nhead"])
    bx.tick_params(axis="x", labelsize=TICK)
    for t in bx.get_xticklabels():
        t.set_linespacing(1.0)
    bx.set_xlim(-0.2, 2.2)
    bx.set_ylim(-0.05, 1.08)
    bx.set_ylabel(r"$\kappa$ of the network's prediction")
    bx.set_xlabel("value map blind to identity", labelpad=2)
    bx.legend(loc="lower left", handlelength=1.6, labelspacing=0.25)
    panel(bx, "b", "the same attention", dx=22)
    h, l = ax.get_legend_handles_labels()
    _legend_below(fig, h, l, 0.19, ncol=2)
    save(fig, path)


_READER_MARKS = {  # measure: (colour, marker, filled); attribution by removal in grey, told apart by shape
    "sensitivity": (BLUE, "o", True), "confidence": (OCHRE, "o", True), "lookback": (TEAL, "o", True),
    "loo": (GREY, "s", True), "contextcite": (GREY, "D", False)}


def reader_auroc(panels, measures, path):
    """A pretrained reader (the paper's Experiment 5): per dataset, per model, each score's AUROC for answers
    that contradict the document against answers that agree with it, a dot and its 95% interval, coloured by score, in
    fixed slots so that a score sits at the same height in both panels; chance (0.5) dashed.
    panels: [(dataset title, [(model title, n, wrong, {measure: (auroc, lo, hi)})])] (exp6_detection.panels);
    measures: ((key, label)) in slot order."""
    with plt.rc_context():
        use_style()
        _reader_auroc(panels, measures, path)


def _reader_auroc(panels, measures, path):
    fig, axes = plt.subplots(1, len(panels), figsize=(WIDTH, 2.25), sharex=True, sharey=True, squeeze=False)
    axes = axes[0]
    fig.subplots_adjust(left=0.02, right=0.985, top=0.9, bottom=0.265, wspace=0.06)
    slots = [k for k, _ in measures]
    step = len(slots) + 1.4  # a group's slots, one per score, and a row for its model's name
    handles = {}
    for (ax, (title, groups)), letter in zip(zip(axes, panels), "ab"):
        ax.axvline(0.5, color=GREY, lw=0.6, ls="--", zorder=1)
        for g, (model, n, wrong, ms) in enumerate(groups):
            base = g * step
            for j, k in enumerate(slots):
                if k not in ms:
                    continue
                a, lo, hi = ms[k]
                col, marker, filled = _READER_MARKS[k]
                y = base + j
                ax.plot([lo, hi], [y, y], "-", color=col, lw=1.0, solid_capstyle="butt", zorder=2)
                handles[k] = ax.plot([a], [y], marker, color=col, ls="none", zorder=3,
                                     ms=4.4 if k == "sensitivity" else 3.8, mfc=col if filled else "white",
                                     mec="white" if filled else col, mew=0.4 if filled else 0.8)[0]
            ax.text(0.515, base - 0.85, f"{model} ({wrong} of {n} contradict)", fontsize=TICK, ha="left",
                    va="baseline")
        ax.set_xlim(0.45, 1.0)
        ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.set_xticklabels(["0.5", "0.6", "0.7", "0.8", "0.9", "1"])
        ax.grid(axis="x", color=LIGHT, lw=0.4, alpha=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", left=False, labelleft=False)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("AUROC")
        panel(ax, letter, title, dx=0)
    bottom = (max(len(gr) for _, gr in panels) - 1) * step + len(slots) - 1
    axes[0].set_ylim(bottom + 0.6, -1.9)
    axes[0].text(0.507, bottom, "chance", fontsize=SMALL, color=GREY, ha="left", va="center")
    keys = [k for k in slots if k in handles]
    labels = dict(measures)
    fig.legend([handles[k] for k in keys], [labels[k] for k in keys], loc="upper center",
               bbox_to_anchor=(0.5, 0.095), ncol=len(keys), fontsize=TICK, handlelength=1.0, columnspacing=1.6,
               handletextpad=0.4)
    save(fig, path)
