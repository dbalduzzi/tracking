"""Experiment 1 on ordinary text, at the token before a repeated name (§6.1; the weighing-or-selecting figure,
panel b): at the prefix P of a passage that has continued P with the same C at least twice, do the heads that
weigh the earlier continuations know C?

Pythia-70m and -160m (final checkpoints) and Qwen2.5-0.5B read 300 WikiText-103 windows with 438 such sites
(multi-word names and fixed compounds: "David Lee", "New York"); the cause is a consistent rename C -> C'. At
each site every head is classed as weighing or selecting the earlier continuations (frames.site_class), and
its centre at the newest continuation is compared with that continuation's value: κ of Definition 3 in the
head's input metric, pooled over the sites. A head weighs where it weighs at more than half its sites, knows
where κ > 0.5, and is an induction head where its prefix-matching score is at least 0.3 (fixed before any
centre was measured).

The run's code is pretrained/prefix/ (passages, measurement, analysis; run during revision as "k12"), and its
passages and per-model measurements ship in the cache, pretrained/prefix/runs/. Its per-head summary ships
beside them, pretrained/prefix/heads_natural.json, with the run's full report (k12_report.txt) and decision
counts (k12_summary.json). This module loads it: heads() gives the figure's points; recompute() recomputes the
summary and the counts from the measurements, without the models (seconds).
"""

import json
import os

from . import settings

FOLDER = ("pretrained", "prefix")
MODELS = (("pythia-70m", "Pythia-70m"), ("pythia-160m", "Pythia-160m"), ("qwen", "Qwen2.5-0.5B"))


def path(name="heads_natural.json"):
    """A file of the shipped summary."""
    return os.path.join(settings.CACHE, *FOLDER, name)


def load():
    """The per-head summary as shipped: thresholds, and per model [layer][head] arrays of κ (None where
    undefined), share of sites weighing and prefix-matching score."""
    with open(path()) as f:
        return json.load(f)


def heads(data=None):
    """The figure's points: {model title: [(share of sites weighing, κ clipped to [−1, 1], induction head)]},
    one tuple per head in layer-major order. An undefined κ (none in the shipped models) is drawn at −1."""
    data = load() if data is None else data
    out = {}
    for key, title in MODELS:
        m = data["models"][key]
        pts = []
        for kr, sr, pr in zip(m["kappa"], m["share_weighing"], m["prefix_score"]):
            for k, s, p in zip(kr, sr, pr):
                k = -1.0 if k is None else min(max(k, -1.0), 1.0)
                pts.append((s, k, p >= data["induction_min"]))
        out[title] = pts
    return out


def recompute():
    """The per-head summary (as heads_natural.json) and the decision counts (as k12_summary.json), recomputed
    from the shipped measurements (pretrained/prefix/runs/meas/), printing the run's report as it goes."""
    from .pretrained.prefix import analyse
    counts = analyse.main()
    return analyse.heads_summary(), counts
