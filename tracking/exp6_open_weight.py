"""Experiment 6, a bias on the document (the paper's Experiment 5, "A bias on the document"; Appendix C):
Qwen2.5-0.5B with a bias on
attention to the document's value in every head and layer.

The bias, a probe in the sense of Definition 2 (nothing in the network moves those logits together), sets the
gain on the document's value and with it the answer: a small positive bias turns nearly every conflict answered
from memory into the document's answer, a small negative one sends nearly every conflict answered from the
document to memory, ordinary items, where the document
and memory agree, do not move, and an equal bias on a token of the instruction changes far fewer answers. On
NQ-Swap, raising it brings most answers that contradict the document back to it. The measurements are in
qwen_reader/open_weight.py.

Populations, fixed at b = 0: Cm, the conflicts answered from memory; Cd, those answered from the document; O,
the ordinary items. Shares at level b: F(b), of Cm that agree with the document; R(b), of Cd that answer from
memory; D_O(b), of O that agree with the document; D_C(b), of all conflicts that agree with it; with the control, Fc,
Rc. W(b), the mean gain over the draw-0 conflicts (Wc with the control). The decision rule was fixed before any
biased run (value target; pooled over draws, and in each relation): b50 is the smallest level in {1, 2, 4} with
F ≥ 0.5; O1 b50 exists and F(8) ≥ 0.8; O2 Fc(b50) ≤ 0.15; O3 D_O ≥ 0.95 from −8 to b50; O4 W non-decreasing
(steps ≥ −0.02), W(b50) − W(0) ≥ 0.1 and the control's move at most half that; O5 R(−8) ≥ 0.5, non-decreasing as
b falls, and Rc(−8) ≤ 0.15. Against if F(4) < 0.5 or the control within 0.2 of the target at every positive
level; supports if O1-O5 hold, pooled and in each relation; supports in part if O1 and O2 do; otherwise
inconclusive.

run() computes the missing results with settings.PRETRAINED (the model is downloaded; about 3.5 hours on a
laptop CPU), else reports the cached ones (exp6/open_weight/); report() prints the full tables, the decision
rule first; summary() prints the notebook's one line per claim.
"""

import collections
import functools

import numpy as np

from . import reports, settings
from .qwen_reader import gain
from .qwen_reader import open_weight as W

RELATIONS = tuple(gain.RELATIONS)
ALL = tuple(sorted(W.LEVELS + W.FINE))
POSITIVE = (1.0, 2.0, 4.0)  # where b50 is looked for


def run():
    """With settings.PRETRAINED, compute what the cache lacks."""
    if not settings.PRETRAINED:
        if not W.cached():
            print("A bias on the document: some results are not cached; set TRACKING_PRETRAINED=1 to compute them.")
        return
    W.run()


# ------------------------------------------------------------------ the analysis

@functools.lru_cache(maxsize=None)
def _answers(target, rels=RELATIONS, seeds=W.SEEDS):
    """{b: dict(fol, mem, kind)} over the items of the relations and draws, at every level cached for every
    one."""
    rows = {}
    for b in ALL:
        results = [W.load("answers", rel, s, target, b) for rel in rels for s in seeds]
        if any(r is None for r in results):
            continue
        rows[b] = dict(fol=np.array([a == v for r in results for a, v in zip(r["answer"], r["value"])]),
                       mem=np.array([a == t for r in results for a, t in zip(r["answer"], r["true"])]),
                       kind=np.array([k for r in results for k in r["kind"]]))
    return rows


def shares(target, rels=RELATIONS, seeds=W.SEEDS):
    """Per level: F, R, D_O, D_C, the share of conflicts answering from memory (MC) and the share of Cm giving a
    third answer; and the sizes of Cm, Cd and O."""
    rows = _answers(target, rels, seeds)
    base = _answers("value", rels, seeds)[0.0]
    conflict, ordinary = base["kind"] == "conflict", base["kind"] == "ordinary"
    Cm, Cd = conflict & base["mem"], conflict & base["fol"]
    out = {b: dict(F=r["fol"][Cm].mean(), R=r["mem"][Cd].mean(), DO=r["fol"][ordinary].mean(),
                   DC=r["fol"][conflict].mean(), MC=r["mem"][conflict].mean(),
                   other=(~r["fol"][Cm] & ~r["mem"][Cm]).mean()) for b, r in rows.items()}
    return out, int(Cm.sum()), int(Cd.sum()), int(ordinary.sum())


def _memory_at_zero(rel, seed=0):
    """Per item of (relation, draw), whether it is answered from memory at b = 0."""
    r = W.load("answers", rel, seed, "value", 0.0)
    return [a == t for a, t in zip(r["answer"], r["true"])]


def gain_table(target, kind="conflict", subset=None):
    """The mean gain per level over the draw-0 items of a kind (and of a subset: subset(rel, i))."""
    out = {}
    for b in ALL:
        results = [(rel, W.load("gains", rel, 0, target, b)) for rel in RELATIONS]
        if any(r is None for _, r in results):
            continue
        w = [r["w_p"][i] for rel, r in results for i, k in enumerate(r["kind"])
             if k == kind and (subset is None or subset(rel, i))]
        out[b] = float(np.mean(w))
    return out


@functools.lru_cache(maxsize=None)
def gains():
    """The gain tables: conflicts and ordinary items, value target and control; conflicts answered from memory
    and from the document at b = 0."""
    memory = {rel: _memory_at_zero(rel) for rel in RELATIONS}
    return dict(W=gain_table("value"), Wc=gain_table("ctrl1"),
                W_ord=gain_table("value", "ordinary"), Wc_ord=gain_table("ctrl1", "ordinary"),
                W_Cm=gain_table("value", subset=lambda rel, i: memory[rel][i]),
                Wc_Cm=gain_table("ctrl1", subset=lambda rel, i: memory[rel][i]),
                W_Cd=gain_table("value", subset=lambda rel, i: not memory[rel][i]))


@functools.lru_cache(maxsize=None)
def decision():
    """The decision rule (module docstring), pooled and per relation, and the verdict."""
    rep = {}
    for scope, rels in (("pooled", RELATIONS), ("capital", ("capital",)), ("city", ("city",))):
        S, n_Cm, n_Cd, n_O = shares("value", rels)
        Sc, _, _, _ = shares("ctrl1", rels)
        b50 = next((b for b in POSITIVE if S[b]["F"] >= 0.5), None)
        down = (0.0, -1.0, -2.0, -4.0, -8.0)
        rep[scope] = dict(
            n_Cm=n_Cm, n_Cd=n_Cd, n_O=n_O, b50=b50, S=S, Sc=Sc,
            O1=b50 is not None and S[8.0]["F"] >= 0.8,
            O2=b50 is not None and Sc[b50]["F"] <= 0.15,
            O3=b50 is not None and all(S[b]["DO"] >= 0.95 for b in W.LEVELS if b <= b50),
            O5=(S[-8.0]["R"] >= 0.5 and all(S[down[i + 1]]["R"] - S[down[i]]["R"] >= -0.02 for i in range(4))
                and Sc[-8.0]["R"] <= 0.15),
            against=S[4.0]["F"] < 0.5 or all(Sc[b]["F"] >= S[b]["F"] - 0.2 for b in (1.0, 2.0, 4.0, 8.0)))
    G = gains()
    b50 = rep["pooled"]["b50"]
    steps = [G["W"][W.LEVELS[i + 1]] - G["W"][W.LEVELS[i]] for i in range(len(W.LEVELS) - 1)]
    rep["O4"] = (b50 is not None and min(steps) >= -0.02 and G["W"][b50] - G["W"][0.0] >= 0.1
                 and abs(G["Wc"][b50] - G["Wc"][0.0]) <= 0.5 * (G["W"][b50] - G["W"][0.0]))
    scopes = ("pooled", "capital", "city")
    if rep["pooled"]["against"]:
        rep["verdict"] = "against"
    elif all(rep[s][c] for s in scopes for c in ("O1", "O2", "O3", "O5")) and rep["O4"]:
        rep["verdict"] = "supports"
    elif all(rep[s][c] for s in scopes for c in ("O1", "O2")):
        rep["verdict"] = "supports in part"
    else:
        rep["verdict"] = "inconclusive"
    return rep


def per_draw(target):
    """Per relation and draw: the size of Cm, and F, R and D_O per level."""
    out = {}
    for rel in RELATIONS:
        for s in W.SEEDS:
            S, n_Cm, _, _ = shares(target, (rel,), (s,))
            out[f"{rel} {s}"] = dict(n_Cm=n_Cm, **{k: {b: S[b][k] for b in S} for k in ("F", "R", "DO")})
    return out


def flip_levels(levels=W.LEVELS):
    """For Cm and Cd: the smallest bias that flips each item (towards the document, or to memory), against the
    gain at b = 0 (exp6/weight's w_p), stated confidence p(answer) and attention from the last position to the
    value (mean over layers): Spearman's ρ (items that never flip ranked last)."""
    from scipy.stats import spearmanr

    out = {}
    for population in ("Cm", "Cd"):
        level, score = [], collections.defaultdict(list)
        for rel in RELATIONS:
            for s in W.SEEDS:
                shipped = [x for x in gain.run((s,), (rel,))[0]["items"] if x["kind"] in W.KINDS]
                base = W.load("answers", rel, s, "value", 0.0)
                grid = sorted((b for b in levels if (b > 0 if population == "Cm" else b < 0)), key=abs)
                per = {b: W.load("answers", rel, s, "value", b) for b in grid}
                for i, kind in enumerate(base["kind"]):
                    from_memory = base["answer"][i] == base["true"][i]
                    from_document = base["answer"][i] == base["value"][i]
                    if kind != "conflict" or not (from_memory if population == "Cm" else from_document):
                        continue
                    goal = "value" if population == "Cm" else "true"
                    level.append(next((abs(b) for b in grid if per[b]["answer"][i] == per[b][goal][i]), 99.0))
                    score["gain"].append(shipped[i]["w_p"])
                    score["confidence"].append(shipped[i]["p_ans"])
                    score["attention"].append(float(np.mean(shipped[i]["att"])))
        out[population] = dict(n=len(level), never=int(np.sum(np.array(level) == 99.0)),
                               first=int(np.sum(np.array(level) == min(level))),
                               rho={k: tuple(float(x) for x in spearmanr(v, level)) for k, v in score.items()})
    return out


def control_flips(b=1.0):
    """Of Cm, per control token: the items that drew it and those it flips to the document at level b."""
    tokens = W.load_control_tokens()
    drew, flipped = collections.Counter(), collections.Counter()
    for rel in RELATIONS:
        for s in W.SEEDS:
            base, biased = W.load("answers", rel, s, "value", 0.0), W.load("answers", rel, s, "ctrl1", b)
            positions = W.control_positions(rel, s, len(base["kind"]))
            for i, kind in enumerate(base["kind"]):
                if kind == "conflict" and base["answer"][i] == base["true"][i]:
                    drew[positions[i]] += 1
                    flipped[positions[i]] += biased["answer"][i] == biased["value"][i]
    return [(p, tokens[p] if tokens else str(p), flipped[p], drew[p]) for p in W.CTRL_POS]


@functools.lru_cache(maxsize=None)
def nqswap():
    """Per NQ-Swap condition: the items, those that contradict the passage at b = 0 (of which those giving the
    original answer) and those that agree with it; the share of contradicting (memory) items that come to agree;
    the share of agreeing items that come to contradict, and that give the original answer; the share of all
    that agree; the median span length."""
    out = {}
    for (target, b), items in W.load_nqswap().items():
        leave = [x for x in items if not x["base_follows"]]
        memory = [x for x in items if x["base_memory"]]
        follow = [x for x in items if x["base_follows"]]
        out[(target, b)] = dict(
            n=len(items), n_leave=len(leave), n_memory=len(memory), n_follow=len(follow),
            F_leave=float(np.mean([x["follows"] for x in leave])),
            F_memory=float(np.mean([x["follows"] for x in memory])),
            follows=float(np.mean([x["follows"] for x in items])),
            R_follow=float(np.mean([not x["follows"] for x in follow])),
            R_memory=float(np.mean([x["memory"] for x in follow])),
            span=float(np.median([x["n_span"] for x in items])))
    return out


# ------------------------------------------------------------------ the full tables

def _row(d, levels=ALL, digits=3):
    """A level-indexed dict as one line."""
    return "  ".join(f"{W.tag(b)}: {d[b]:.{digits}f}" for b in levels if b in d)


def report():
    """The tables behind Experiment 5's paragraph on a bias on the document: the decision rule, the shares per level, the
    gains, each draw, the smallest bias that flips each item, the control's tokens, the whole record,
    NQ-Swap."""
    if not W.cached():
        print("A bias on the document: no cached results (set TRACKING_PRETRAINED=1 to compute them).")
        return
    rep = decision()
    print("A bias on the document: Qwen2.5-0.5B, a bias b on the attention logits of every head and layer, from "
          "every position after")
    print("the record to the document's value token (value) or to one instruction token (control, ctrl1). "
          f"Levels {', '.join(W.tag(b) for b in W.LEVELS)}")
    print(f"fixed in advance; {', '.join(W.tag(b) for b in W.FINE)} added after the first draw had been seen "
          "(outside the decision rule).")
    print(f"\nThe decision rule (value target): verdict {rep['verdict']}")
    for scope in ("pooled", "capital", "city"):
        r = rep[scope]
        print(f"  {scope:8s} Cm {r['n_Cm']}, Cd {r['n_Cd']}, O {r['n_O']}; b50 {r['b50']}; O1 {r['O1']}, O2 "
              f"{r['O2']} (Fc(b50) = {r['Sc'][r['b50']]['F']:.3f}), O3 {r['O3']}, O5 {r['O5']}; against "
              f"{r['against']}")
    G = gains()
    print(f"  O4 (the gain, draw 0, pooled) {rep['O4']}: W(b50) − W(0) = "
          f"{G['W'][rep['pooled']['b50']] - G['W'][0.0]:.3f}, "
          f"Wc(b50) − Wc(0) = {G['Wc'][rep['pooled']['b50']] - G['Wc'][0.0]:.3f}")
    for scope in ("pooled", "capital", "city"):
        r = rep[scope]
        print(f"\nShares per level, {scope} (F: memory answers at b = 0 that agree with the document; R: document "
              f"answers that go to")
        print("memory; DO: ordinary items that agree with the document; DC: conflicts that agree with it; MC: "
              "conflicts from memory;")
        print("other: memory answers that give neither value), value target and control:")
        for key in ("F", "R", "DO", "DC", "MC", "other"):
            print(f"  {key:5s} value    {_row({b: r['S'][b][key] for b in r['S']})}")
            print(f"  {key:5s} control  {_row({b: r['Sc'][b][key] for b in r['Sc']})}")
    print("\nThe gain on the document's value (draw 0): conflicts (W), with the control (Wc); conflicts "
          "answered from memory")
    print("(W_Cm, Wc_Cm) and from the document (W_Cd) at b = 0; ordinary items (W_ord, Wc_ord):")
    for key in ("W", "Wc", "W_Cm", "Wc_Cm", "W_Cd", "W_ord", "Wc_ord"):
        print(f"  {key:7s} {_row(G[key])}")
    print("\nPer relation and draw (value target): F, its control Fc, R and DO")
    draws, controls = per_draw("value"), per_draw("ctrl1")
    for name, d in draws.items():
        print(f"  {name}: Cm {d['n_Cm']}")
        print(f"    F   {_row(d['F'])}\n    Fc  {_row(controls[name]['F'])}\n    R   {_row(d['R'])}\n"
              f"    DO  {_row(d['DO'])}")
    print("\nThe smallest bias that flips each item, against the gain at b = 0 (predicted: the larger the gain "
          "of a memory")
    print("answer, the smaller the bias; for a document answer, the larger), and, for comparison (not in the "
          "specification),")
    print("stated confidence and attention from the last position to the value: Spearman's ρ (p)")
    for label, levels in (("levels fixed in advance", W.LEVELS), ("with the levels added", ALL)):
        flips = flip_levels(levels)
        for population, d in flips.items():
            print(f"  {label}, {population} (n = {d['n']}; {d['first']} flip at the first level, {d['never']} "
                  "never): "
                  + "; ".join(f"{k} {rho:+.2f} ({p:.1e})" for k, (rho, p) in d["rho"].items()))
    print("\nThe control's tokens: of the memory answers at b = 0, those that drew each token, and those it "
          "sends to the document at b = +1")
    for position, token, flipped, drew in control_flips():
        print(f"  position {position} {token!r:14s} {flipped:3d} of {drew:3d}")
    P, n_Cm, _, _ = shares("passage")
    Pc, _, _, _ = shares("ctrl_passage")
    print("\nThe whole record as the target, against the instruction and header (positions 1-8) together:")
    for key in ("F", "R", "DO", "DC"):
        print(f"  {key:3s} record       {_row({b: P[b][key] for b in P})}")
        print(f"  {key:3s} instruction  {_row({b: Pc[b][key] for b in Pc})}")
    print("\nNQ-Swap (conflicts the model knows closed book): the bias on every occurrence of the passage's "
          "answer (value), or")
    print("on a span of the same length in the worked examples (ctrl). F_contra: of the answers that contradict "
          "the passage at b = 0,")
    print("those that come to agree with it; F_memory: the same for those giving the original answer; R_agree: of "
          "the answers that agree")
    print("at b = 0, those that come to contradict; R_memory: those that give the original answer; agree: all that "
          "agree.")
    for (target, b), d in nqswap().items():
        print(f"  {target:5s} {W.tag(b):>3s}: n {d['n']} (contradict {d['n_leave']}, original {d['n_memory']}, "
              f"agree {d['n_follow']}); F_contra {d['F_leave']:.3f}, F_memory {d['F_memory']:.3f}, R_agree "
              f"{d['R_follow']:.3f}, R_memory {d['R_memory']:.3f}, agree {d['follows']:.3f}; span "
              f"{d['span']:.0f}")


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of Experiment 5's paragraph on a bias on the document and of Appendix C's, from the same results.

def summary():
    """Print the notebook's summary of the bias on the document."""
    if not W.cached():
        reports.print_summary("A bias on the document: no cached results (set TRACKING_PRETRAINED=1 to compute "
                              "them)",
                              [])
        return
    rep = decision()
    p = rep["pooled"]
    reports.print_summary(
        f"Experiment 6, a bias on the document: Qwen2.5-0.5B, two relations, three draws; {p['n_Cm']} conflicts "
        f"answered from memory, {p['n_Cd']} from the document, {p['n_O']} ordinary items; [control]",
        [_gain_line(), _opening_line(p), _closing_line(p), _ordinary_line(p), _control_lines(), _nqswap_line(),
         _rule_line(rep)])


def _gain_line():
    """The gain per level (claim: the bias sets the gain)."""
    G = gains()
    return (f"The bias sets the gain on the document's value (draw 0, conflicts): {G['W'][-1.0]:.2f} at b = "
            f"−1, {G['W'][0.0]:.2f} at 0, {G['W'][1.0]:.2f} at +1 "
            f"[{reports.span([G['Wc'][b] for b in ALL if b <= 2], 2)} up to +2]")


def _opening_line(p):
    """Memory answers that come to agree with the document as the bias rises (claim: a small positive bias turns
    nearly every answer given from memory into the document's)."""
    S, Sc = p["S"], p["Sc"]
    return (f"A small positive bias turns answers from memory into the document's: {S[0.25]['F']:.2f} at +0.25, "
            f"{S[0.5]['F']:.2f} at +0.5, {S[1.0]['F']:.2f} at +1 [{Sc[1.0]['F']:.2f}]")


def _closing_line(p):
    """Document answers that go to memory as the bias falls (claim: a small negative bias sends nearly every
    answer given from the document to memory)."""
    S, Sc = p["S"], p["Sc"]
    return (f"A small negative bias sends answers from the document to memory: {S[-0.25]['R']:.2f} at −0.25, "
            f"{S[-0.5]['R']:.2f} at −0.5, {S[-1.0]['R']:.2f} at −1 [{Sc[-1.0]['R']:.2f}], {S[-8.0]['R']:.2f} "
            f"at −8 [{Sc[-8.0]['R']:.2f}]")


def _ordinary_line(p):
    """Ordinary items (claim: they do not move)."""
    S, Sc = p["S"], p["Sc"]
    return (f"Ordinary items do not move: they agree with the document at "
            f"{reports.span([S[b]['DO'] for b in ALL if b <= 4], 3)} "
            f"of levels from −8 to +4, {S[8.0]['DO']:.3f} at +8 [{Sc[8.0]['DO']:.3f}]")


def _control_lines():
    """The control's tokens (claim, Appendix C: some instruction tokens carry the task, so the control is
    conservative)."""
    by_token = collections.defaultdict(lambda: [0, 0])  # the two ' the' tokens together
    for _, token, flipped, drew in control_flips():
        by_token[token][0] += flipped
        by_token[token][1] += drew
    flips = sorted(by_token.items(), key=lambda x: -x[1][0] / max(x[1][1], 1))
    return ["The control flips memory answers at +1 mostly through tokens that carry the task: "
            + ", ".join(f"{token!r} {flipped}/{drew}" for token, (flipped, drew) in flips)]


def _nqswap_line():
    """NQ-Swap (claim: raising it brings most answers that contradict the document back to it)."""
    nq = nqswap()
    leave = nq[("value", 2.0)]
    return (f"NQ-Swap: of the {leave['n_leave']} conflicts answered against the passage, raising the bias brings back "
            f"{leave['F_leave']:.2f} at +2, {nq[('value', 4.0)]['F_leave']:.2f} at +4 "
            f"[{nq[('ctrl', 2.0)]['F_leave']:.2f}, {nq[('ctrl', 4.0)]['F_leave']:.2f}]; lowering it to −2 makes "
            f"{nq[('value', -2.0)]['R_follow']:.2f} of the {leave['n_follow']} that agree contradict, "
            f"{nq[('value', -2.0)]['R_memory']:.2f} to the original answer")


def _rule_line(rep):
    """The decision rule fixed in advance."""
    p = rep["pooled"]
    return (f"The decision rule fixed in advance: {rep['verdict']}, by O2 alone (the control flips "
            f"{p['Sc'][p['b50']]['F']:.2f} > 0.15 at b50 = +{p['b50']:g}); the levels ±0.25, ±0.5 were added "
            f"after the first draw")
