"""k13 Part 2 (and Part 3 on the second model): Experiment 6 with OLMo-2-0425-1B in place of Qwen2.5-0.5B.

gain.py and open_weight.py are run unchanged in their logic, with gain.MODEL set to the second model before it is
loaded (gain's own cache folder, exp6/, is not written: run_one and the open-weight answers are called directly
and saved under runs/part2/olmo/, _store.OUT). Run in its own process: importing it switches gain to OLMo.

Usage: python -m tracking.qwen_reader.detection.olmo weight | open | open_distractor | nqbuild | nqmeasure
"""

import os
import sys
import time

os.environ.setdefault("TRACKING_NQSWAP_THREADS", "1")
import numpy as np
import torch

torch.set_num_threads(1)

from ._store import save, load, exists, out  # noqa: E402
from .. import gain as G  # noqa: E402
from .. import open_weight as OW  # noqa: E402
from . import lookback as LB  # noqa: E402

MODEL = "allenai/OLMo-2-0425-1B"
G.MODEL = MODEL
G.THREADS = 1
VALUE_LEVELS = (-4.0, -2.0, -1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 2.0, 4.0)
CTRL_LEVELS = (-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0)


def weight():
    """gain.py's measurements (run_one) for both relations and draws 0-2, and Lookback features of the same
    items."""
    for seed in G.SEEDS:
        for rel in G.RELATIONS:
            name = f"{rel}_{seed}.json"
            if not exists("part2", "olmo", "weight", name):
                r = G.run_one(rel, seed)
                save(r, "part2", "olmo", "weight", name)
                print(name, r["n_known"], "of", r["n_facts"], f"{r['seconds']:.0f}s", flush=True)
            lb = f"{rel}_{seed}.npz"
            if not exists("part3", "olmo", lb):
                r = load("part2", "olmo", "weight", name)
                span, allst = LB.handbuilt(G, rel, seed, r)
                np.savez(out("part3", "olmo", lb), span=span, all=allst)
                print(lb, span.shape, flush=True)


_ITEMS = {}


def build(rel, seed=0):
    """open_weight.build's items for the second model (checked against its own gain results, not the shipped
    ones)."""
    if (rel, seed) not in _ITEMS:
        facts, vals, keep = G.known(rel)
        items = G.make_items(rel, seed, facts, vals, keep, OW.KINDS)
        measured = [s for s in load("part2", "olmo", "weight", f"{rel}_{seed}.json")["items"]
                    if s["kind"] in OW.KINDS]
        assert [s["text"] for s in measured] == [it["text"] for it in items]
        prefix_ids = G.lm()["tok"](G.open_prefix(G.RELATIONS[rel])).input_ids
        for it, s, c in zip(items, measured, OW.control_positions(rel, seed, len(items))):
            it["full"] = prefix_ids + it["ids"]
            it["v_abs"], it["record"], it["queries"] = OW._spans(it, len(prefix_ids))
            it["ctrl1"] = [c]
            it["shipped_answer"] = s["answer"]
        _ITEMS[(rel, seed)] = (items, vals)
    return _ITEMS[(rel, seed)]


def open_weight():
    """open_weight.answers for the value target and the instruction control, draw 0."""
    for rel in G.RELATIONS:
        items, vals = build(rel, 0)
        conds = [("value", b) for b in VALUE_LEVELS] + [("ctrl1", b) for b in CTRL_LEVELS]
        for target, b in conds:
            name = f"{rel}_0_{target}_{OW.tag(b)}.json"
            if exists("part2", "olmo", "open", name):
                continue
            t0 = time.time()
            res = OW.answers(items, vals, target, b)
            res.update(rel=rel, seed=0, target=target, b=b, seconds=time.time() - t0,
                       kind=[it["kind"] for it in items], value=[it["value"] for it in items],
                       true=[it["true"] for it in items], fact=[it["fact"] for it in items],
                       ctrl_token=[G.lm()["tok"].decode([it["full"][it["ctrl1"][0]]]) for it in items])
            save(res, "part2", "olmo", "open", name)
            print(name, f"{res['seconds']:.0f}s", flush=True)
        if True:
            same = np.mean([a == it["shipped_answer"] for a, it in
                            zip(load("part2", "olmo", "open", f"{rel}_0_value_+0.json")["answer"], items)])
            print(rel, "b=0 answers equal to gain.py's:", same, flush=True)


DIST_LEVELS = (0.5, 1.0, 2.0, 4.0)


def open_distractor():
    """Deviation (27 Nov): opening the weight on distractor items (draw 0), where OLMo's wrong answers are: the
    value target (the asked record's value token) and the instruction control at DIST_LEVELS, and b = 0."""
    for rel in G.RELATIONS:
        facts, vals, keep = G.known(rel)
        allk = G.make_items(rel, 0, facts, vals, keep)
        measured = load("part2", "olmo", "weight", f"{rel}_0.json")["items"]
        assert [m["text"] for m in measured] == [it["text"] for it in allk]
        prefix_ids = G.lm()["tok"](G.open_prefix(G.RELATIONS[rel])).input_ids
        items = []
        for it, m in zip(allk, measured):
            if it["kind"] != "distractor":
                continue
            it["full"] = prefix_ids + it["ids"]
            it["v_abs"], it["record"], it["queries"] = OW._spans(it, len(prefix_ids))
            it["ctrl1"] = [OW.control_positions(rel, 0, 1)[0]]
            it["true"] = it["value"] if it["true"] is None else it["true"]
            it["shipped_answer"] = m["answer"]
            items.append(it)
        rng = np.random.default_rng([7, 0, 5])
        for it in items:
            it["ctrl1"] = [int(rng.choice(OW.CTRL_POS))]
        for target, b in [("value", 0.0)] + [(t, b) for b in DIST_LEVELS for t in ("value", "ctrl1")]:
            name = f"{rel}_0_{target}_{OW.tag(b)}.json"
            if exists("part2", "olmo", "open_distractor", name):
                continue
            res = OW.answers(items, vals, target, b)
            res.update(rel=rel, target=target, b=b, value=[it["value"] for it in items],
                       other=[it["other"] for it in items], fact=[it["fact"] for it in items],
                       shipped=[it["shipped_answer"] for it in items])
            save(res, "part2", "olmo", "open_distractor", name)
            print(name, flush=True)


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "weight":
        weight()
    elif step == "open":
        open_weight()
    elif step == "open_distractor":
        open_distractor()
    elif step in ("nqbuild", "nqmeasure"):
        from . import olmo_nq
        getattr(olmo_nq, step)()
