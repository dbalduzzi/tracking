"""Experiment 6 (the paper's Experiment 5, "A pretrained reader"; §6.3): how well each score marks the answers
that contradict the document, as AUROC with 95% bootstrap intervals, in Qwen2.5-0.5B and OLMo-2-0425-1B, on NQ-Swap
(conflicts on questions the model knows closed book) and on the hand-built city distractors.

The scores: the answer's sensitivity to the document's value (the gain w_p of exp6_qwen_reader and exp6_nqswap,
from swaps), stated confidence, a Lookback Lens detector (Chuang et al., 2024) trained on the items and
cross-fitted, and, on NQ-Swap, leave-one-out of the answer sentence (both models) and ContextCite (Qwen only).

OLMo and the Lookback Lens were run during revision ("k13"); the code is qwen_reader/detection/, and every
per-item result ships in the cache, pretrained/reader_k13/runs/ (OLMo's measurements, both models' Lookback
features, Qwen's frame for the one bias, a probe). The numbers the figure needs ship beside them,
pretrained/reader_k13/auroc.json, copied from the run's summary (k13_summary.json, with its full tables in
k13_analysis.txt). Qwen's NQ-Swap sensitivity, confidence, leave-one-out and ContextCite are those of
exp6_nqswap's report. This module loads them; figure() draws them (figures.reader_auroc); recompute()
recomputes the run's whole summary from the per-item results, without the models (under a minute).
"""

import json
import os

from . import settings

FOLDER = ("pretrained", "reader_k13")
DATASETS = (("nqswap", "NQ-Swap, conflicts"), ("city_distractor", "hand-built city distractors"))
MODELS = (("qwen", "Qwen2.5-0.5B"), ("olmo", "OLMo-2-1B"))
MEASURES = (("sensitivity", "sensitivity to the document"), ("confidence", "stated confidence"),
            ("lookback", "Lookback Lens"), ("loo", "leave-one-out"), ("contextcite", "ContextCite"))


def path(name="auroc.json"):
    """A file of the shipped summary."""
    return os.path.join(settings.CACHE, *FOLDER, name)


def load():
    """The shipped summary: about, measures, models, and rows, one per dataset, model and measure, each with
    auroc, lo, hi (the 95% interval), n (items), wrong (answers that contradict the document) and source (its keys in
    k13_summary.json)."""
    with open(path()) as f:
        return json.load(f)


def panels(data=None):
    """The figure's data: [(dataset title, [(model title, n, wrong, {measure: (auroc, lo, hi)})])], in the
    order of DATASETS and MODELS; a measure not computed for a model is absent."""
    data = load() if data is None else data
    out = []
    for ds, ds_title in DATASETS:
        groups = []
        for model, m_title in MODELS:
            rows = [r for r in data["rows"] if r["dataset"] == ds and r["model"] == model]
            if rows:
                groups.append((m_title, rows[0]["n"], rows[0]["wrong"],
                               {r["measure"]: (r["auroc"], r["lo"], r["hi"]) for r in rows}))
        out.append((ds_title, groups))
    return out


def summary(data=None):
    """One line per dataset and model: n, answers that contradict the document, and each measure's AUROC."""
    for ds_title, groups in panels(data):
        for m_title, n, wrong, ms in groups:
            vals = ", ".join(f"{name} {ms[k][0]:.2f}" for k, name in MEASURES if k in ms)
            print(f"{ds_title}, {m_title} (n={n}, {wrong} contradict): {vals}")


def figure(path_out):
    """The detection figure (fig_reader_auroc)."""
    from . import figures

    figures.reader_auroc(panels(), MEASURES, path_out)


def recompute(what="all"):
    """The run's summary (as k13_summary.json), recomputed from the shipped per-item results
    (pretrained/reader_k13/runs/), printing the run's tables as it goes; needs scikit-learn for the Lookback
    Lens."""
    from .qwen_reader.detection import analyse
    return analyse.summary(what)
