"""The three schematic figures (no data), drawn at the printed width in the shared style (figures.use_style:
jacframe/style.py with the paper's type sizes).

Figure 1 (a, b, c): tracking. Notation as in the paper: q_{t+1} = f_q(q_t, a_t, ξ_t), x_t = f_x(q_t),
z_{t+1} = G(x_t, z_t, y_t), a prediction p_t = p(z_t) and its residual r_t = x_t − p(z_t). (a) The square: a cause u
reaches the input through the world (ochre, ∂_u x_t) and the prediction through the system (blue, ∂_u p_t), and the
residual compares them, its response the ignorance Δ_u = ∂_u r_t; (b) the same paths unrolled from a source three steps
back, the acts clamped; (c) the four verdicts, in a row below (a) and (b).
Figure 2: the intrinsic prediction and the weight. (a) A running average, y = p + Γ (x − p), its lines of different
weight crossing where the input equals the prediction; (b) a response to the residual, y = Γ(µ) (x − p), at three
settings of the weight, every line passing through the intrinsic prediction; (c) a world signal moves it and
translates the family; (d) the optimal gain λ / (λ + n) against the modelled uncertainty λ.
Figure 3 (head_frame): an attention head is a frame. (a) An induction head at the trigger's next occurrence: its held
value H, the attended average of the older continuations, its gain γ, the attention on the newest, and the output
H + γ (C − H); (b) the world changes the continuations and the centre moves with them.
Each figure is drawn in its own matplotlib style context, so the other figures keep theirs.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch  # noqa: E402

from jacframe import style  # noqa: E402

from .figures import SIZE, SMALL, TICK, WIDTH, fig_panel, panel, save, use_style  # noqa: E402


def tracking_ab(path):
    """Figure 1 (a, b)."""
    with plt.rc_context():
        _tracking_ab(path)


def pivot(path):
    """Figure 2."""
    with plt.rc_context():
        _pivot(path)


def head_frame(path):
    """Figure 3: an attention head is a frame."""
    with plt.rc_context():
        _head_frame(path)


# the ignorance's symbol, a bold capital delta (the paper's \\ign); Computer Modern Bold has it at
# U+00A2
_BOLD_CM = os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "cmb10.ttf")


def _ignorance(ax, xy, rest, color, fontsize, **kw):
    """A label that opens with the bold Delta of the ignorance, followed by the mathtext rest (e.g.
    "${}_u=\\partial_u r_t$"), placed with its left end at xy (data coordinates)."""
    bold = FontProperties(fname=_BOLD_CM, size=fontsize)
    delta = TextArea("\u00a2", textprops=dict(fontproperties=bold, color=color))
    tail = TextArea(rest, textprops=dict(fontsize=fontsize, color=color))
    box = HPacker(children=[delta, tail], align="baseline", pad=0, sep=-0.4)
    kw.setdefault("box_alignment", (0, 0.5))
    ab = AnnotationBbox(box, xy, frameon=False, pad=0, zorder=6, **kw)
    ax.add_artist(ab)
    return ab


def _tracking_ab(path):
    """Figure 1, in the shared style: (a) the square and (b) the causal graph unrolled, side by side, drawn on
    one canvas in inches so that their nodes, arrows and type match; (c) the four verdicts below them."""
    use_style()
    H = 3.75  # the figure's height, inches
    fig = plt.figure(figsize=(WIDTH, H))
    ax = fig.add_axes([0, 0, 1, 1])  # the canvas: data units are inches
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, H)
    ax.axis("off")
    head = H - 0.16  # the headings' baseline
    xb = 2.95
    fig_panel(fig, (xb - 0.02) / WIDTH, head / H, "b", "the paths unrolled")
    y_world, y_state = _causal_graph(ax, xb, head - 0.2)
    fig_panel(fig, 0.02 / WIDTH, head / H, "a", "the square")
    _square(ax, 0.75, y_state, y_world - y_state)  # its rows level with (b)'s world and state
    yc = y_state - 0.78
    fig_panel(fig, 0.02 / WIDTH, yc / H, "c", "four verdicts after the world moves")
    _verdicts(fig, H, bottom=0.27, top=yc - 0.34)
    save(fig, path)


_R = 0.145  # a node's radius in Figure 1, inches, in both (a) and (b)
_PATH, _EDGE = 1.5, 0.9  # line widths: the world's and the system's paths; other edges


def _node(ax, xy, label, edge=None, color=None, lw=_EDGE, r=_R, fs=SIZE):
    """A circled node of Figure 1 at xy (inches)."""
    edge, color = edge or style.INK, color or style.INK
    ax.add_patch(Circle(xy, r, facecolor="white", edgecolor=edge, lw=lw, zorder=3))
    ax.text(xy[0], xy[1] - 0.01, label, ha="center", va="center", fontsize=fs, color=color, zorder=4)


def _link(ax, a, b, color, lw=_EDGE, ls="-", ra=_R, rb=_R, cross=False):
    """An arrow of Figure 1 from the node at a to the node at b (inches, radii ra and rb), crossed out where
    cross."""
    (x0, y0), (x1, y1) = a, b
    d = np.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / d, (y1 - y0) / d
    p0, p1 = (x0 + ux * ra, y0 + uy * ra), (x1 - ux * rb, y1 - uy * rb)
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, color=color, lw=lw, ls=ls,
                                 zorder=2, shrinkA=0, shrinkB=0))
    if cross:
        ax.plot((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, "x", color=style.GREY, ms=5, mew=1.0, zorder=4)


def _square(ax, ox, oy, S):
    """Figure 1a: the commutative square of side S, its lower left node at (ox, oy) inches. A cause u reaches the input
    x_t through the world (ochre) and the prediction p_t = p(z_t) through the system (blue); the residual r_t
    compares them, and its response is the ignorance. The prediction tracks the cause when the square
    commutes."""
    OCHRE, BLUE, INK, GREY = style.OCHRE, style.BLUE, style.INK, style.GREY
    u, x, z, p = (ox, oy + S), (ox + S, oy + S), (ox, oy), (ox + S, oy)
    _node(ax, u, "$u$", OCHRE, OCHRE, 1.2)
    _node(ax, x, "$x_t$")
    _node(ax, z, "$z_t$")
    _node(ax, p, "$p_t$", BLUE, BLUE, 1.2)
    _link(ax, u, x, OCHRE, _PATH)
    _link(ax, u, z, BLUE, _PATH)
    _link(ax, z, p, BLUE, _PATH)
    _link(ax, p, x, GREY, _EDGE, ":")
    ax.text(ox + S / 2, oy + S + 0.06, "the world", ha="center", va="bottom", fontsize=TICK, color=OCHRE)
    ax.text(ox - 0.07, oy + S / 2, "the system", ha="right", va="center", rotation=90, fontsize=TICK,
            color=BLUE)
    ax.text(x[0], x[1] + _R + 0.05, r"$\partial_u x_t$", ha="center", va="bottom", fontsize=SIZE, color=OCHRE)
    ax.text(p[0], p[1] - _R - 0.05, r"$\partial_u p_t$", ha="center", va="top", fontsize=SIZE, color=BLUE)
    ax.text(z[0], z[1] - _R - 0.05, "the cause's trace\nin the state", ha="center", va="top", fontsize=TICK,
            color=BLUE, linespacing=1.1)
    xr, ym = ox + S + 0.1, oy + S / 2
    ax.text(xr, ym + 0.22, "$r_t$", fontsize=SIZE, color=GREY, va="center")
    _ignorance(ax, (xr, ym), r"${}_u=\partial_u r_t$", INK, TICK)
    ax.text(xr + 0.13, ym - 0.2, r"$=\partial_u x_t-\partial_u p_t$", fontsize=TICK, va="center")
    ax.text(ox + S / 2 + 0.1, oy - _R - 0.4, r"tracks when the square commutes: $\partial_u p_t=\partial_u x_t$",
            ha="center", va="baseline", fontsize=TICK)


def _causal_graph(ax, x0, y_top):
    """Figure 1b: the causal graph, columns t-3 .. t and the prediction, with the world's path (ochre) and the
    system's (blue) from the cause to the present. Drawn in grid units (a column apart is 1) scaled so that a
    node's radius is _R, its row labels' left edge near x0 and its top at y_top (inches). Returns the heights
    of its world and state rows."""
    OCHRE, BLUE, INK, GREY, LIGHT = style.OCHRE, style.BLUE, style.INK, style.GREY, style.LIGHT
    r = 0.31  # a node's radius in grid units
    s = _R / r  # inches per grid unit
    xmin, ytop = -1.3, 2.6

    def at(x, y):
        """Grid units to inches."""
        return x0 + s * (x - xmin), y_top - s * (ytop - y)

    Yw, Yi, Yz = 2.1, 1.05, 0.0
    Ya = (Yw + Yi) / 2
    nodes = {}

    def node(key, x, y, label, edge=INK, lw=_EDGE, color=INK, small=False):
        rr = 0.15 if small else _R
        _node(ax, at(x, y), label, edge, color, lw, r=rr, fs=SMALL if small else SIZE)
        nodes[key] = (at(x, y), rr)

    def edge(a, b, color=INK, lw=_EDGE, ls="-", cross=False):
        (pa, ra), (pb, rb) = nodes[a], nodes[b]
        _link(ax, pa, pb, color, lw, ls, ra, rb, cross)

    node("xi", 0, Yw, r"$\xi_{t-3}$", OCHRE, 1.2, OCHRE)
    for c, lab in ((1, "t-2"), (2, "t-1"), (3, "t")):
        node(f"s{c}", c, Yw, rf"$q_{{{lab}}}$")
        node(f"x{c}", c, Yi, rf"$x_{{{lab}}}$")
    node("z1", 1, Yz, r"$z_{t-2}$", LIGHT, color=GREY)
    node("z2", 2, Yz, r"$z_{t-1}$")
    node("z3", 3, Yz, r"$z_t$")
    node("p", 4, Yz, r"$p_t$", BLUE, 1.2, BLUE)
    node("a1", 1.5, Ya, r"$a_{t-2}$", LIGHT, color=GREY, small=True)
    node("a2", 2.5, Ya, r"$a_{t-1}$", LIGHT, color=GREY, small=True)
    for a, b in (("xi", "s1"), ("s1", "s2"), ("s2", "s3"), ("s3", "x3")):  # the world's path
        edge(a, b, OCHRE, _PATH)
    edge("s1", "x1")  # readouts that feed the system
    edge("s2", "x2")
    for a, b in (("x1", "z2"), ("x2", "z3"), ("z2", "z3"), ("z3", "p")):  # the system's path
        edge(a, b, BLUE, _PATH)
    edge("z1", "z2", LIGHT)
    edge("x1", "a1", LIGHT)  # the acts, clamped at their actual values
    edge("x2", "a2", LIGHT)
    edge("a1", "s2", LIGHT, ls=(0, (3, 2)), cross=True)
    edge("a2", "s3", LIGHT, ls=(0, (3, 2)), cross=True)
    edge("p", "x3", GREY, ls=":")  # the residual
    ax.text(*at(3.72, 0.62), r"$r_t$", fontsize=SIZE, color=GREY)
    ax.text(*at(3.14, 1.6), r"$\partial_u x_t$", fontsize=SIZE, color=OCHRE, va="center")
    ax.text(*at(4.0, -0.37), r"$\partial_u p_t$", fontsize=SIZE, color=BLUE, ha="center", va="top")
    ax.text(*at(0, Yw + 0.36), r"$u=\xi_{t-3}$", fontsize=SIZE, color=OCHRE, ha="center", va="baseline")
    for y, lab in ((Yw, "world"), (Ya, r"acts ($\times$)"), (Yi, "input"), (Yz, "state")):
        ax.text(*at(-0.42, y), lab, fontsize=TICK, color=GREY, ha="right", va="center")
    return at(0, Yw)[1], at(0, Yz)[1]


def _verdicts(fig, H, bottom, top):
    """Figure 1c: the four verdicts in a row, the input x and a prediction p after the world moves; the axes
    span bottom to top (inches, in a figure H inches high)."""
    BLUE, INK, LIGHT, GREY = style.BLUE, style.INK, style.LIGHT, style.GREY
    t = np.linspace(0, 10, 400)
    t0, lag = 3.0, 1.2
    x = np.where(t < t0, 0.0, 1.0)
    cases = [
        (r"tracks: $\kappa=1$", np.where(t < t0 + lag, 0.0, 1.0)),
        (r"stopped clock: $\kappa=0$", np.full_like(t, 0.5)),
        (r"misknowledge: $\kappa<0$", np.where(t < t0 + lag, 0.0, -1.0)),
        (r"false value: $\kappa=1$", np.where(t < t0 + lag, 0.45, 1.45)),
    ]
    left, gap, right = 0.12, 0.24, 0.04
    w = (WIDTH - left - right - 3 * gap) / 4
    for i, (title, p) in enumerate(cases):
        a = fig.add_axes([(left + i * (w + gap)) / WIDTH, bottom / H, w / WIDTH, (top - bottom) / H])
        a.axvline(t0, color=LIGHT, lw=0.7, ls=":")
        a.plot(t, x, color=INK, lw=1.3, label="input $x$")
        a.plot(t, p, color=BLUE, lw=1.3, label="prediction $p$")
        if i == 0:
            a.text(t0 + 0.3, 1.75, "the world moves", fontsize=SMALL, color=GREY, va="top")
        if i == 1:
            a.plot(t0, 0.5, "o", ms=4, mfc="white", mec=BLUE, mew=0.9, zorder=5)
            a.text(t0 + 0.35, 0.1, "right once", fontsize=TICK, color=INK, va="top")
        a.set_xticks([])
        a.set_yticks([])
        a.set_ylim(-1.35, 1.95)
        a.set_xlim(0, 10)
        a.set_title(title, loc="left", fontsize=SIZE, pad=3)
        a.set_xlabel("time", labelpad=2, fontsize=TICK)
        if i == 0:
            a.legend(loc="lower right", handlelength=1.3, borderaxespad=0.1, labelspacing=0.2)


def _pivot(path):
    """Figure 2, in the shared style: four panels on the intrinsic prediction and the weight."""
    use_style()
    plt.rcParams.update({"xtick.major.size": 0, "ytick.major.size": 0})
    fig, axs = plt.subplots(1, 4, figsize=(WIDTH, 2.2),
                            gridspec_kw=dict(width_ratios=[1, 1, 1.25, 0.95]))
    fig.subplots_adjust(left=0.05, right=0.94, top=0.8, bottom=0.17, wspace=0.3)
    x = np.linspace(-3, 3, 400)
    dot = dict(color=style.OCHRE, ms=4.5, zorder=5)
    _estimator(axs[0], dot)
    _comparator(axs[1], x, dot)
    _world_moves_it(axs[2], x, dot)
    _optimal_gain(axs[3])
    save(fig, path)


def _comparator(ax, x, dot):
    """Figure 2b: a response to the residual at three settings of the weight, through the intrinsic
    prediction."""
    blues = style.BLUES
    xh = 0.0
    for g, c in zip((0.5, 1.0, 2.0), blues):
        ax.plot(x, np.tanh(g * (x - xh)), color=c, lw=1.3)
    ax.plot([xh], [0], "o", **dot)
    ax.text(0.35, -0.22, "intrinsic\nprediction $\\hat x$", fontsize=TICK, va="top", linespacing=1.1)
    ax.set_xticks([xh])
    ax.set_xticklabels([r"$\hat x$"])
    ax.set_yticks([0])
    ax.set_xlabel("input $x$")
    panel(ax, "b", "three settings\nof the weight", dx=6)


def _world_moves_it(ax, x, dot):
    """Figure 2c: a world signal moves the intrinsic prediction and translates the family."""
    blues, OCHRE, GREY, LIGHT = style.BLUES, style.OCHRE, style.GREY, style.LIGHT
    x0, x1 = -0.9, 0.9
    for g in (0.5, 1.0, 2.0):
        ax.plot(x, np.tanh(g * (x - x0)), color=LIGHT, lw=1.0)
    for g, c in zip((0.5, 1.0, 2.0), blues):
        ax.plot(x, np.tanh(g * (x - x1)), color=c, lw=1.3)
    ax.plot([x0], [0], "o", color=GREY, ms=4, zorder=5)
    ax.plot([x1], [0], "o", **dot)
    arrow = dict(arrowstyle="-|>", color=OCHRE, lw=0.9, mutation_scale=7)
    ax.annotate("", xy=(x1, 1.2), xytext=(x0, 1.2), arrowprops=arrow)
    ax.text(0, 1.3, "a world signal arrives", ha="center", fontsize=TICK)
    ax.set_ylim(-1.1, 1.55)
    ax.set_xticks([x0, x1])
    ax.set_xticklabels([r"$\hat x$", r"$\hat x'$"])
    ax.set_yticks([0])
    ax.set_xlabel("input $x$")
    panel(ax, "c", "the world moves the\nintrinsic prediction", dx=6)


def _estimator(ax, dot):
    """Figure 2a: a running average, an estimator that reports its estimate, its lines of different
    weight crossing where the input equals the prediction."""
    blues, INK = style.BLUES, style.INK
    p = 0.6
    xs = np.linspace(-2.5, 3, 50)
    ax.plot(xs, xs, ":", color=INK, lw=0.8)
    ax.text(1.75, 2.55, "$y=x$", fontsize=TICK, ha="right", va="center")
    for g, c in zip((0.25, 0.55, 0.9), blues):
        ax.plot(xs, p + g * (xs - p), color=c, lw=1.3)
    ax.plot([p], [p], "o", **dot)
    ax.annotate(r"$\hat x$", (p, p), (1.05, -0.55), fontsize=TICK)
    ax.set_xticks([p])
    ax.set_xticklabels([r"$\hat x$"])
    ax.set_yticks([])
    ax.set_xlabel("input $x$")
    ax.set_ylabel("response $y$", labelpad=2)
    panel(ax, "a", "a running average", dx=10)


def _optimal_gain(ax):
    """Figure 2d: the optimal gain lambda / (lambda + n) against the modelled uncertainty lambda."""
    blues = style.BLUES
    pp = np.linspace(0, 4, 300)
    for n, c in zip((2.0, 1.0, 0.5), blues):
        ax.plot(pp, pp / (pp + n), color=c, lw=1.3)
        ax.text(4.08, 4 / (4 + n), f"$n={n:g}$", fontsize=TICK, va="center")
    ax.set_ylim(0, 1)
    ax.set_xlim(0, 4.95)
    ax.set_yticks([0, 1])
    ax.set_xticks([0])
    ax.set_xlabel(r"uncertainty $\lambda$")
    ax.set_ylabel(r"gain $\Gamma$", labelpad=0)
    panel(ax, "d", "the optimal gain", dx=6)


def _head_frame(path):
    """Figure 3, in the shared style: (a) an induction head at the trigger's next occurrence, its
    held value, its gain and its centre; (b) the world changes the continuations and the centre
    moves with them. Each panel: the token strip, the values on a line, and a short key."""
    use_style()
    fig, axs = plt.subplots(1, 2, figsize=(WIDTH, 2.45))
    fig.subplots_adjust(left=0.0, right=1.0, top=0.92, bottom=0.0, wspace=0.06)
    _induction_head(axs[0], world=False)
    _induction_head(axs[1], world=True)
    fig_panel(fig, 0.004, 0.935, "a", "an induction head")
    fig_panel(fig, axs[1].get_position().x0 + 0.004, 0.935, "b", "the world changes the continuations")
    save(fig, path)


def _induction_head(ax, world):
    """One panel of Figure 3: a token strip in which the trigger A was followed by B1, B2, B3, the
    head's attention from A's next occurrence to those continuations, and their values on a line,
    with the held value H (the older continuations' attended average), the newest continuation's
    value C and the output o = H + gamma (C - H); a key below. With world, the world has changed the
    continuations and the centre moves with them."""
    OCHRE, BLUE, INK, GREY, LIGHT = style.OCHRE, style.BLUE, style.INK, style.GREY, style.LIGHT
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.55, 5.0)
    Y, W, Hh = 3.55, 0.7, 0.72  # the strip's centre line, a token's width and height
    sub = ("1", "2", "3")
    prime = "'" if world else ""
    tokens = [
        ("A", 0.55), (None, 1.35), ("…", 2.08), ("A", 2.8), (None, 3.6), ("…", 4.33), ("A", 5.05),
        (None, 5.85), ("…", 6.58), ("A", 7.3),
    ]
    cont_x = [x for lab, x in tokens if lab is None]
    k = 0
    for lab, x in tokens:
        if lab == "…":
            ax.text(x, Y, r"$\ldots$", ha="center", va="center", fontsize=SIZE, color=GREY)
            continue
        if lab is None:
            text = rf"$B_{sub[k]}{prime}$"
            edge = OCHRE if world else (INK if k == 2 else GREY)
            k += 1
        else:
            text, edge = "$A$", INK
        query = x == tokens[-1][1]
        ax.add_patch(
            FancyBboxPatch(
                (x - W / 2, Y - Hh / 2), W, Hh, boxstyle="round,pad=0,rounding_size=0.08",
                fc="white", ec=BLUE if query else edge, lw=1.3 if query else 0.8, zorder=3,
            )
        )
        ax.text(x, Y - 0.02, text, ha="center", va="center", fontsize=SIZE + 0.5, zorder=4)
    xq = tokens[-1][1]
    ax.text(xq + W / 2 + 0.15, Y, "query", ha="left", va="center", fontsize=TICK, color=BLUE)
    # the head's attention, from the query to each continuation: the older two grey, the newest blue
    top = Y + Hh / 2
    for x, lw, col in zip(cont_x, (0.9, 0.9, 1.6), (GREY, GREY, BLUE)):
        ax.add_patch(
            FancyArrowPatch(
                (xq, top), (x, top), arrowstyle="-|>", mutation_scale=7, color=col, lw=lw,
                connectionstyle="arc3,rad=0.32", shrinkA=1, shrinkB=1, zorder=2,
            )
        )
    ax.text((xq + cont_x[2]) / 2, top + 0.4, r"$\gamma$", ha="center", va="bottom", fontsize=SIZE + 0.5,
            color=BLUE)
    # the values on a line
    yl = 1.45
    ax.plot([0.3, 9.7], [yl, yl], color=INK, lw=0.6, zorder=1)
    ax.text(9.7, yl + 0.12, "value", ha="right", va="bottom", fontsize=TICK, color=GREY)
    v_old, C, gam = (0.9, 2.5), 6.9, 0.4
    H = sum(v_old) / 2
    shift = 3.55
    v = [u + shift for u in v_old] if world else list(v_old)
    Hn = sum(v) / 2
    below = dict(ha="center", va="top", fontsize=SIZE)
    dashed = dict(color=LIGHT, lw=0.6, ls=(0, (2, 1.5)), zorder=1)

    def key(lines):
        for j, line in enumerate(lines):
            ax.text(0.15, 0.25 - 0.5 * j, line, ha="left", va="center", fontsize=TICK)

    if world:
        for x, u in zip(cont_x[:2], v):  # each older continuation to its value
            ax.plot([x, u], [Y - Hh / 2 - 0.05, yl + 0.1], **dashed)
        for u, s in zip(v_old, sub):
            ax.plot(u, yl, "o", mfc="white", mec=LIGHT, mew=0.8, ms=3.4, zorder=4)
            ax.text(u, yl - 0.25, rf"$B_{s}$", color=LIGHT, **below)
        ax.plot(H, yl, "o", mfc="white", mec=GREY, mew=0.9, ms=4.5, zorder=5)
        ax.text(H, yl - 0.25, "$H$", color=GREY, **below)
        for u, s in zip(v, sub):
            ax.plot(u, yl, "o", color=INK, ms=3.0, zorder=4)
            ax.text(u, yl - 0.25, rf"$B_{s}'$", **below)
        ax.plot(Hn, yl, "o", color=OCHRE, ms=5.5, zorder=6)
        ax.text(Hn, yl - 0.25, "$H'$", color=OCHRE, **below)
        ax.add_patch(FancyArrowPatch((H, yl + 0.35), (Hn, yl + 0.35), arrowstyle="-|>", mutation_scale=8,
                                     color=OCHRE, lw=1.0, zorder=5))
        ax.text((H + Hn) / 2, yl + 0.5, "the centre moves", ha="center", va="bottom", fontsize=TICK,
                color=OCHRE)
        key([r"$B_k'$: the continuations, changed by the world",
             r"$H'$: the centre moves with them",
             "the head knows the continuation"])
        return
    o = H + gam * (C - H)
    for x, u in zip(cont_x, v + [C]):  # each continuation to its value
        ax.plot([x, u], [Y - Hh / 2 - 0.05, yl + 0.1], **dashed)
    for u, s in zip(v, sub):
        ax.plot(u, yl, "o", color=GREY, ms=3.0, zorder=4)
        ax.text(u, yl - 0.25, rf"$B_{s}$", color=GREY, **below)
    ax.plot(H, yl, "o", color=OCHRE, ms=5.5, zorder=6)
    ax.text(H, yl - 0.25, "$H$", color=OCHRE, **below)
    ax.plot(C, yl, "o", color=INK, ms=3.6, zorder=5)
    ax.text(C, yl - 0.25, "$C$", **below)
    ax.plot(o, yl, "o", color=BLUE, ms=4.5, zorder=5)
    ax.text(o, yl - 0.25, "$o$", color=BLUE, **below)
    ax.add_patch(FancyArrowPatch((H, yl + 0.35), (o, yl + 0.35), arrowstyle="-|>", mutation_scale=8,
                                 color=BLUE, lw=1.0, zorder=5))
    ax.text((H + o) / 2, yl + 0.62, r"$\gamma\,(C-H)$", ha="center", va="bottom", fontsize=TICK, color=BLUE)
    key([r"$H$: the older continuations' attended average",
         r"$\gamma$: the attention on the newest, set by its logit $\mu$, the weight",
         r"output $o=H+\gamma\,(C-H)$, with $C$ the newest's value",
         r"centre: $C=H$, where turning $\mu$ changes nothing"])
