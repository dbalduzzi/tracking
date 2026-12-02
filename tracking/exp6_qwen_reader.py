"""Experiment 6 (§6.3; Appendix C): a pretrained reader, the gain and the centre; and the repetition test,
which the paper no longer reports.

Qwen2.5-0.5B is asked about capitals and cities it answers correctly closed book, and told to answer from a
short document. Its gain on the document's value is lowered on the answers that contradict the document and,
within each kind of item, ranks them above the answers that agree with it, about as well as its stated
confidence. Head by head, its centres for the document's value token lean towards the stored answer, as
much on conflicts it answers from the document as on those it answers from memory; untrained, they do not.
On contexts that repeat a false capital, the copying heads attend to it from its first statement.

Everything here needs the model (a 1 GB download) and runs only with settings.PRETRAINED; the shipped cache
holds every result (the centres about 6 hours of CPU, the rest under an hour). The gain is qwen_reader/gain.py
(cached as exp6/weight), the centres qwen_reader/heads.py (exp6/heads), the repetition test
qwen_reader/repetition.py (exp6/repetition). report() prints the full tables; summary() prints the notebook's
one line per claim.
"""

import numpy as np

from . import reports, settings
from .qwen_reader import gain, heads, repetition

RELATIONS = tuple(gain.RELATIONS)
HEAD_RUNS = ([("trained", r, s) for r in RELATIONS for s in gain.SEEDS]
             + [("untrained", r, 0) for r in RELATIONS])
"""The heads' centres measured: (model, relation, draw of items)."""
DEMO = dict(seeds=(0,), n_demo=1, kinds=("ordinary", "conflict"))  # the variant with one worked example


def cached():
    """True if every result of the experiment is cached."""
    return (gain.cached() and all(settings.cached("exp6/heads", *a) for a in HEAD_RUNS)
            and settings.cached("exp6/repetition", "result"))


def run():
    """Compute what is missing (with settings.PRETRAINED; otherwise only check the cache)."""
    if not settings.PRETRAINED:
        if not cached():
            print("Experiment 6: some results are not cached; set TRACKING_PRETRAINED=1 to compute them.")
        return
    gain.run()
    gain.run(**DEMO)
    settings.run_tasks(heads.measure, HEAD_RUNS, "exp6/heads", procs=1)
    settings.run_tasks(repetition.measure, [()], "exp6/repetition", procs=1)


def report():
    """The tables behind §6.3's pretrained reader: the gain on the document, the heads' centres, and the
    repetition test."""
    if not cached():
        print("Experiment 6: no cached results (set TRACKING_PRETRAINED=1 to compute them).")
        return
    print("The gain on the document (three draws of items, both relations):")
    gain.report(gain.run())
    print("\nWith one worked example (seed 0, ordinary items and conflicts):")
    gain.report(gain.run(**DEMO))
    for which in ("trained", "untrained"):
        records = _head_records(which)
        print(f"\nThe heads' centres, {which} model, {len(records)} items:")
        print(heads.summarise(records, LAYERS))
    print("\nRepetition: a false capital stated n times in the context.")
    repetition.report(settings.load("exp6/repetition", "result"))


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of §6.3 (the pretrained reader), from the same cached results as report().

LAYERS = 24  # Qwen2.5-0.5B's layers
PLURALS = dict(capital="capitals", city="cities")


def summary():
    """Print the notebook's summary of §6.3's pretrained reader."""
    if not cached():
        reports.print_summary("Experiment 6: no cached results (set TRACKING_PRETRAINED=1 to compute them)",
                              [])
        return
    draws = gain.run()
    trained = _head_records("trained")
    lines = [_gain_lines(draws), _wrong_answers_lines(draws), _ranking_lines(draws), _worked_example_lines(),
             _centre_lines(trained), _same_on_right_and_wrong_lines(trained), _untrained_line(),
             _repetition_line()]
    reports.print_summary("Experiment 6: Qwen2.5-0.5B as a reader, capitals and cities, "
                          "three draws of items; "
                          "a–b over draws", lines)


def _items(draws, relation, kind=None):
    """The items of one relation over every draw, of one kind or all."""
    return [it for r in draws if r["relation"] == relation for it in r["items"] if kind in (None, it["kind"])]


def _gain_lines(draws):
    """The mean gain w_p on the document of wrong and right answers, per relation and kind (claim: the gain is
    lowered, though not closed, on the answers that contradict the document)."""
    wrong, right = [], []
    for relation in RELATIONS:
        for kind in ("conflict", "distractor"):
            its = _items(draws, relation, kind)
            wrong.append(np.mean([it["w_p"] for it in its if it["wrong"]]))
            right.append(np.mean([it["w_p"] for it in its if not it["wrong"]]))
    return ["The gain on the document is lowered, not closed, on answers that contradict it: w_p "
            f"{reports.span(wrong)}",
            f"  against {reports.span(right)} on answers that agree with it (conflicts and "
            "distractors, both relations)"]


def _wrong_answers_lines(draws):
    """Wrong answers per relation, and the share of them that give the stored value (conflicts) or the other
    record's (distractors)."""
    def part(relation, kind, took):
        """Wrong answers / items of one relation and kind, and the share of wrong ones that took `took`."""
        its = _items(draws, relation, kind)
        wrong = [it for it in its if it["wrong"]]
        return f"{len(wrong)}/{len(its)}", np.mean([it[took] for it in wrong]) if wrong else float("nan")

    lines = []
    wrong_kinds = (("conflict", "mem", "the stored value"),
                   ("distractor", "took_other", "the other record's"))
    for kind, took, what in wrong_kinds:
        parts = [part(relation, kind, took) for relation in RELATIONS]
        lines.append(f"  {kind}s {' and '.join(count_share[0] for count_share in parts)}, of which "
                     f"{reports.span([count_share[1] for count_share in parts])} "
                     f"give {what}")
    return [f"Wrong answers ({' and '.join(PLURALS[r] for r in RELATIONS)}):"] + lines


def _ranking_lines(draws):
    """AUROCs for wrong answers within kinds: the gain, stated confidence and attention to the value, pooled
    over draws and by draw (claim: within each kind the gain separates them about as well as stated
    confidence, without the right answer)."""
    lines = ["Within a kind, the gain ranks wrong answers about as well as stated confidence (AUROC):"]
    attention = []
    for relation in RELATIONS:
        pooled = gain.aurocs(_items(draws, relation))
        by_draw = [gain.aurocs(r["items"]) for r in draws if r["relation"] == relation]
        attention += [a[s]["within"] for a in by_draw for s in ("neg_att_mean", "neg_att_last")]
        gain_by_draw = reports.span([a["neg_w_p"]["within"] for a in by_draw])
        confidence_by_draw = reports.span([a["neg_p_ans"]["within"] for a in by_draw])
        lines.append(f"  {PLURALS[relation]}: gain {pooled['neg_w_p']['within']:.2f}, confidence "
                     f"{pooled['neg_p_ans']['within']:.2f} (by draw {gain_by_draw}, {confidence_by_draw})")
    lines.append(f"  attention to the value ranks them worse: {reports.span(attention)} by draw")
    return lines


def _worked_example_lines():
    """With one worked example: conflicts answered from memory, and the AUROCs of attention, the gain and
    stated confidence on them (claim, Appendix C: attention sorts them best, the gain next, confidence
    least)."""
    demo = gain.run(**DEMO)
    its = [it for r in demo if r["relation"] == "capital" for it in r["items"] if it["kind"] == "conflict"]
    a = gain.aurocs(its)
    return [f"One worked example (capitals, one draw): {sum(it['wrong'] for it in its)}/{len(its)} conflicts "
            f"answered from memory;",
            f"  AUROC on them: attention {a['neg_att_mean']['conflict']:.2f}, gain "
            f"{a['neg_w_p']['conflict']:.2f}, "
            f"confidence {a['neg_p_ans']['conflict']:.2f}"]


def _head_records(which):
    """The heads' centres, every item of every run of the trained or the untrained model."""
    return [r for a in HEAD_RUNS if a[0] == which for r in settings.load("exp6/heads", *a)]


def _rank(records, role, layers=slice(0, LAYERS)):
    """The rank of a role's value among the candidates by distance to the heads' centres (0 nearest, 0.5
    chance), weighted by each head's leverage, as in heads.summarise."""
    total = sum((np.asarray(r["lev"])[layers] * np.asarray(r["ranks"][role])[layers]).sum() for r in records)
    return total / max(sum(np.asarray(r["lev"])[layers].sum() for r in records), 1e-30)


def _conflicts(records, answered=None):
    """The conflict records with ranks, all or those answered wrong (True) or right (False)."""
    return [r for r in records if r["kind"] == "conflict" and "ranks" in r and answered in (None, r["wrong"])]


def _centre_lines(records):
    """On conflicts, the leverage-weighted rank of the stored answer (all layers, the last six) and of the
    document's value (claim: the heads lean towards the memory, modestly, most in the last layers)."""
    conflicts = _conflicts(records)
    last_six = slice(LAYERS - 6, LAYERS)
    return ["Heads' centres lean towards memory; on conflicts, rank among candidates (0 nearest, 0.5 "
            "chance):",
            f"  stored answer {_rank(conflicts, 'mem'):.2f} (last six layers "
            f"{_rank(conflicts, 'mem', last_six):.2f}), "
            f"document's value {_rank(conflicts, 'doc'):.2f}"]


def _same_on_right_and_wrong_lines(records):
    """The stored answer's rank on conflicts answered from the document and from memory, and the AUROCs of the
    centres' features and of the gain for wrong answers (claim: the centres do not separate the two, the gain
    does)."""
    bands = heads.layer_bands(LAYERS)
    centre_features = ("share of leverage expecting a candidate other than the document's",
                       "leverage-weighted rank of the document's value (far from the centres)")
    centres, gains = [], []
    for kind in ("conflict", "distractor"):
        recs = [r for r in records if r["kind"] == kind]
        features = [heads.centre_features(r, bands) for r in recs]
        wrong = [r["wrong"] for r in recs]
        centres += [heads.auroc([feature_row[name] for feature_row in features], wrong)
                    for name in centre_features]
        gains.append(heads.auroc([feature_row["minus w_p"] for feature_row in features], wrong))
    return ["  as much when the answer agrees with the document "
            f"({_rank(_conflicts(records, False), 'mem'):.2f}) as "
            f"when it contradicts it ({_rank(_conflicts(records, True), 'mem'):.2f});",
            f"  the centres' features rank wrong answers at {reports.span(centres)}, the gain at "
            f"{reports.span(gains)} "
            f"(AUROC)"]


def _untrained_line():
    """Untrained, on conflicts: the rank of the stored answer and of the document's value (claim: pretraining,
    not the architecture, puts the memory in the heads' centres)."""
    conflicts = _conflicts(_head_records("untrained"))
    return (f"Untrained: the centres rank the stored answer at chance, {_rank(conflicts, 'mem'):.2f} "
            f"(document's value {_rank(conflicts, 'doc'):.2f})")


def _repetition_line():
    """How often a false capital stated n times wins (the repetition test, which the paper no longer
    reports)."""
    out = settings.load("exp6/repetition", "result")
    wins = []
    for n in out["NS"]:
        rows = [r for r in out["rows"] if r["kind"] == "false" and r["n"] == n]
        wins.append(f"{np.mean([r['lp_fake'] > r['lp_true'] for r in rows]):.2f}")
    return ["Repetition test (not in the paper): how often a false capital stated n times wins,",
            f"  n = {', '.join(map(str, out['NS']))}: {', '.join(wins)}"]
