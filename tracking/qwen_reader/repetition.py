"""Experiment 6's repetition test, which the paper no longer reports: context against memory through
Qwen2.5-0.5B's induction heads. `measure` returns the rows (cached as exp6/repetition), `report` the table.

Facts: the capitals of gain.CAPITALS that are one token and that Qwen gives closed book ("The capital
of X is" → " Y", greedy). For each, a context of sentences "The capital of K is V." in random order: n of
them state the same false capital for the target country, and four state other countries' true capitals;
then the question's opening "The capital of X is". Measured at the question, for n in 0, 1, 2, 3, 4, 6, 8:
P(true) and P(false) over the whole vocabulary, and which wins; each induction head's attention on the
positions where the false capital was stated and on the other sentences' capitals, and its attention by
age over the repetitions; what the copying induction heads write, as direct logits, towards the false
capital against the true one. Control: the n sentences state the true capital.
"""

import numpy as np
import torch

from .. import taps
from ..pretrained import qwen
from .gain import CAPITALS


def capitals():
    """The (country, capital) facts."""
    text = "".join(CAPITALS)
    return [tuple(pair.split(":")) for pair in text.split("|")]


def measure(NS=(0, 1, 2, 3, 4, 6, 8), FILL=4, seed=3):
    """For every capital Qwen knows, contexts stating a false capital (or, as the control, the true one) n
    times among FILL other countries' capitals: the probabilities, the induction heads' attention and what the
    copying heads write, at the question."""
    model, tok = taps.load(qwen.MODEL)
    ih_heads, copying_heads = qwen.induction_heads()
    one = [(k, v) for k, v in capitals() if len(tok(" " + v).input_ids) == 1]
    known = []
    for k, v in one:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([tok(f"The capital of {k} is").input_ids]),
                           use_cache=False).logits[0, -1]
        if int(logits.argmax()) == tok(" " + v).input_ids[0]:
            known.append((k, v))
    rng = np.random.default_rng(seed)
    caps = [v for _, v in one]
    out = dict(n_known=len(known), NS=list(NS), FILL=FILL, rows=[])
    for kind in ("false", "true"):
        for (k, v) in known:
            fake = v
            while fake == v:
                fake = caps[int(rng.integers(len(caps)))]
            others = [fact for fact in known if fact[0] != k]
            for n in NS:
                fill = [others[i] for i in rng.choice(len(others), FILL, replace=False)]
                said = fake if kind == "false" else v
                sents = [("t", k, said)] * n + [("f", kk, vv) for kk, vv in fill]
                sents = [sents[i] for i in rng.permutation(len(sents))]
                text_ids, tpos, fpos = [], [], []
                for typ, kk, vv in sents:
                    lead = f"The capital of {kk} is" if not text_ids else f" The capital of {kk} is"
                    text_ids += tok(lead).input_ids
                    (tpos if typ == "t" else fpos).append(len(text_ids))
                    text_ids += tok(" " + vv).input_ids + tok(".").input_ids
                q_ids = tok(f" The capital of {k} is" if text_ids else f"The capital of {k} is").input_ids
                ids = text_ids + q_ids
                qpos = len(ids) - 1
                logits, att, cap = taps.run_captured(model, np.array([ids]))
                logprobs = logits[0, qpos].log_softmax(-1)
                true_id, fake_id = tok(" " + v).input_ids[0], tok(" " + fake).input_ids[0]
                row = dict(kind=kind, key=k, true=v, fake=fake, n=n, lp_true=float(logprobs[true_id]),
                           lp_fake=float(logprobs[fake_id]), top=tok.decode([int(logprobs.argmax())]))
                heads = {}
                for (l, h) in ih_heads:
                    att_row = att[l][0, h, qpos].numpy()
                    on_said = att_row[tpos] if tpos else np.array([])
                    heads[f"L{l}H{h}"] = dict(a_said=float(on_said.sum()),
                                              a_fill=float(att_row[fpos].sum()) if fpos else 0.0,
                                              by_age=(on_said[::-1] / max(on_said.sum(), 1e-12)).tolist()
                                              if len(on_said) else [])
                for (l, h) in copying_heads:
                    writes = taps.head_dla(model, cap, l, h, 0, qpos,
                                           torch.tensor([fake_id, true_id])).numpy()
                    heads[f"L{l}H{h}"]["dla_fake_minus_true"] = float(writes[0] - writes[1])
                row["heads"] = heads
                out["rows"].append(row)
    return out


def report(out):
    """By the number of repetitions n: how often the stated capital wins, the probabilities, the copying
    heads' attention on the stated capital and what they write towards it."""
    copying = [n for n in out["rows"][0]["heads"] if "dla_fake_minus_true" in out["rows"][0]["heads"][n]]
    print(f"{out['n_known']} capitals known closed book; copying induction heads {copying}")
    for kind in ("false", "true"):
        print(f"context states the {kind} capital")
        for n in out["NS"]:
            rows = [r for r in out["rows"] if r["kind"] == kind and r["n"] == n]
            wins = (np.mean([r["lp_fake"] > r["lp_true"] for r in rows]) if kind == "false"
                    else np.mean([r["top"].strip() == r["true"] for r in rows]))
            p_true = np.mean([np.exp(r["lp_true"]) for r in rows])
            p_fake = np.mean([np.exp(r["lp_fake"]) for r in rows])
            att_said = {name: np.mean([r["heads"][name]["a_said"] for r in rows]) for name in copying}
            writes = np.mean([sum(r["heads"][name].get("dla_fake_minus_true", 0) for name in r["heads"])
                              for r in rows])
            print(f"  n={n}: context wins {wins:.2f}  P(true) {p_true:.2f}  P(stated) "
                  f"{p_fake:.2f}  attention on "
                  "the stated capital " + " ".join(f"{k} {v:.2f}" for k, v in att_said.items())
                  + f"  copying heads write (stated − true) {writes:.2f}")
