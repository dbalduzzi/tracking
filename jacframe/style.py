"""The figure style: Computer Modern type at the printed size, one palette, and
the printed widths of the papers' class, so that a figure drawn at its width prints at 1:1.

    from jacframe import style
    style.use()                                   # rcParams; returns the palette as a dict
    fig = plt.figure(figsize=(style.TEXTWIDTH, 2.0))
    style.panel(ax, "a", "a short title")         # bold letter, normal-weight title

Colour follows the quantity, in every panel:
  BLUE   the system's own prediction or intrinsic prediction;
  OCHRE  the contrasting series: tracking, the world's path;
  TEAL   a third series only: the readers;
  INK    text and axes, the world's input;
  GREY   references: optimal and untrained systems, secondary lines.
The three hues pass the colour-vision checks pairwise (light background). No reds or purples. An
intrinsic prediction drawn as a point is an OCHRE dot. A sequential ramp is BLUES, light to dark.
"""

# oup-authoring-template [webpdf, contemporary, large], measured with \showthe: 526.376 pt and
# 254.652 pt (1 in = 72.27 pt)
TEXTWIDTH = 526.376 / 72.27  # inches, for figure*
COLUMNWIDTH = 254.652 / 72.27  # inches, for figure

BLUE = "#2a6fb0"
OCHRE = "#b8741c"
TEAL = "#1b9e77"
INK = "#222222"
GREY = "#8a8a8a"
LIGHT = "#cfcfcf"  # rules, grids and faint construction lines
BAND = "#ececec"  # a light grey fill
BLUES = ("#a3c4e4", "#2a6fb0", "#173f66")  # BLUE's hue, light to dark
PALETTE = dict(
    BLUE=BLUE, OCHRE=OCHRE, TEAL=TEAL, INK=INK, GREY=GREY, LIGHT=LIGHT, BAND=BAND, BLUES=BLUES
)

# Type sizes in points at print size: the papers set 8 pt text and 7.5 pt captions
SIZE = 7.5  # labels and titles
TICK = 7.0  # tick labels, legends and annotations
SMALL = 6.5  # the floor, for the odd secondary note
LETTER = 9.0  # panel letters, bold

RC = {
    "font.family": "serif",
    "font.serif": ["cmr10"],
    "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,
    "axes.unicode_minus": True,
    "font.size": SIZE,
    "axes.titlesize": SIZE,
    "axes.titlelocation": "left",
    "axes.titlepad": 3.0,
    "axes.labelsize": SIZE,
    "axes.labelpad": 2.0,
    "xtick.labelsize": TICK,
    "ytick.labelsize": TICK,
    "legend.fontsize": TICK,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4,
    "ytick.minor.width": 0.4,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.minor.size": 1.5,
    "ytick.minor.size": 1.5,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.2,
    "lines.markersize": 4.0,
    "lines.markeredgewidth": 0.8,
    "errorbar.capsize": 1.5,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.2,
    "legend.labelspacing": 0.3,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.pad_inches": 0.01,
    "pdf.fonttype": 42,
}


def use(paper=None):
    """Apply the shared rcParams and return the palette, as a dict of colour names. `paper` is
    ignored (older calls name one)."""
    import logging

    import matplotlib.pyplot as plt
    from cycler import cycler

    # fontTools warns that the Computer Modern fonts carry old timestamps when it embeds them
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    plt.rcParams.update(RC)
    plt.rcParams["axes.prop_cycle"] = cycler(color=[BLUE, OCHRE, TEAL, INK, GREY])
    return dict(PALETTE)


def tint(colour, amount):
    """colour mixed with white: amount 0 is white, 1 the colour (an opaque light fill)."""
    from matplotlib.colors import to_rgb

    return tuple(1 - amount * (1 - c) for c in to_rgb(colour))


def panel(ax, letter, title="", dx=0.0, pad=4.0, gap=10.0):
    """A panel's head: its bold lowercase letter at the axes' top left, moved dx points left (to
    stand over the tick labels), and a short normal-weight title gap points after it."""
    at = dict(xycoords="axes fraction", textcoords="offset points", va="baseline", ha="left")
    ax.annotate(rf"$\mathbf{{{letter}}}$", (0, 1), xytext=(-dx, pad), fontsize=LETTER, **at)
    if title:
        ax.annotate(title, (0, 1), xytext=(-dx + gap, pad), fontsize=SIZE, **at)


def fig_panel(fig, x, y, letter, title="", gap=10.0):
    """A panel's head placed in figure coordinates (x, y the letter's baseline), for schematics."""
    fig.text(x, y, rf"$\mathbf{{{letter}}}$", fontsize=LETTER, va="baseline", ha="left")
    if title:
        w = fig.get_figwidth() * 72.0
        fig.text(x + gap / w, y, title, fontsize=SIZE, va="baseline", ha="left")
