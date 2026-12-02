"""Experiment 8 (§5.2, Explanation and understanding; Figure 8; Appendix C): explaining a chain of
statements.

A context lists statements about eight entities, each saying that x leads to f(x), with f drawn afresh for
each sequence, and asks for f(A) or f(f(A)). Networks trained with the statements alone answer two-hop
questions through the intermediate statement (B's), by a chain of heads; networks given shortcut
statements answer around it. Moving the intermediate alone (test T1) and recombining familiar statements
(test T2) tell the two apart.

run() trains the networks and caches their measurements (exp8/train, exp8/measure, exp8/order_split; the code
is in twohop/); report() prints the full tables; summary() prints the notebook's one line per claim; figure()
draws Figure 8.
"""

from . import reports, settings
from .tables import show
from .twohop import data as D
from .twohop import measure as M
from .twohop import train as T

NETS = settings.by_mode(
    [("chain", "attn", 2, s) for s in (0, 1)] + [("chain", "attn", 3, s) for s in (0, 1, 2)]
    + [("chain", "attn", 4, s) for s in (0, 1)] + [("chain", "mlp", 3, s) for s in (0, 1)]
    + [("deep", "attn", 3, 0)] + [("deep", "attn", 4, s) for s in (0, 1)]
    + [("shortcut", "attn", 2, s) for s in (0, 1)] + [("shortcut", "attn", 3, s) for s in (0, 1, 2)]
    + [("shortcut", "mlp", 3, 0)],
    [("chain", "attn", 3, 0), ("shortcut", "attn", 3, 0)])
STEPS = T.CKPTS[-1]
SHORTCUT_ROUTE = 0.9  # a network answers around the intermediate where it follows the shortcut this often
ANSWERS = 0.5  # ... answers two hops at all where its accuracy is at least this
CHAINS_AT_QUESTION = 0.8  # ... chains at the question where its second hop head attends to C this much
FAMILIES = [("chain_attn2", "chain, 2 layers"), ("chain_attn3", "chain, 3 layers"),
            ("chain_mlp3", "chain, 3 + MLP"),
            ("chain_attn4", "chain, 4 layers"), ("deep_attn4", "3 hops, 4 layers"),
            ("shortcut_attn2", "shortcut, 2 layers"), ("shortcut_attn3", "shortcut, 3 layers"),
            ("shortcut_mlp3", "shortcut, 3 + MLP")]


def run():
    """Train what is missing, then measure it; every result is cached."""
    settings.run_tasks(T.train, [n + (STEPS,) for n in NETS], "exp8/train")
    settings.run_tasks(M.measure, [n + (STEPS, st) for n in NETS for st in T.CKPTS], "exp8/measure")
    settings.run_tasks(M.order_split, [n + (STEPS,) for n in NETS], "exp8/order_split")


def _measurement(network, step):
    """The cached measurement of one checkpoint of a network (cond, arch, layers, seed)."""
    return settings.load("exp8/measure", *network, STEPS, step)


def _route(row):
    """How a network answers two hops: around the intermediate (by the shortcut), not at all, by a chain at
    the question, or by carrying the answer back from B's statement."""
    if row["c_follow_sc"] is not None and row["c_follow_sc"] > SHORTCUT_ROUTE:
        return "around (shortcut)"
    if row["acc2"] < ANSWERS:
        return "none"
    return "chain at the question" if row["hop2_att"] > CHAINS_AT_QUESTION else "carried back from B"


def network_rows():
    """One row per network at the end of training: its accuracy, hop heads, interventions, recombination,
    patching, the second hop head's lemma and gain, the order split, and its route."""
    rows = []
    for network in NETS:
        final = _measurement(network, STEPS)
        heads, interventions, patching = final["heads"], final["interventions"], final["patching"]
        hop1, hop2 = final["hop1_head"], final["hop2_head"]
        bridge = max(heads, key=lambda k: heads[k]["pre"])
        order = settings.load("exp8/order_split", *network, STEPS)
        no_shortcut = final.get("recomb_no_shortcut") or {}
        row = dict(net=T.tag(*network), family=f"{network[0]}_{network[1]}{network[2]}",
                   acc1=final["acc_by_k"]["1"], acc2=final["acc_by_k"]["2"], acc3=final["acc_by_k"]["3"],
                   hop1_head=hop1, hop1_att=heads[hop1]["hop1"], hop2_head=hop2, hop2_att=heads[hop2]["hop2"],
                   pre_att=heads[bridge]["pre"],
                   sc_att=heads[final["sc_head"]]["sc"] if "sc_head" in final else None,
                   a_follow=interventions["a"]["follow_chain"], b_follow=interventions["b"]["follow_chain"],
                   c_follow_sc=interventions["c"]["follow_shortcut"] if "c" in interventions else None,
                   kappa_net_a=interventions["a"]["kappa_net_chain"],
                   kappa_net_b=interventions["b"]["kappa_net_chain"],
                   kappa_hop2_b=interventions["b"]["heads"][hop2]["k_as_hop2"],
                   recomb_func2=final["recomb_func"]["2"], recomb_nosc2=no_shortcut.get("2"),
                   recomb_nosc1=no_shortcut.get("1"),
                   patch_hop2_toCp=patching["patched"]["att_hop2_to_Cp"],
                   patch_pred_Cp=patching["patched"]["pred_Cp"],
                   lemma_dev=max(_measurement(network, step)["lemma_hop2"]["max_dev"] for step in T.CKPTS),
                   lemma_zero=max(_measurement(network,
                                               step)["lemma_hop2"]["max_zero_move"] for step in T.CKPTS),
                   a_hop2_init=_measurement(network, 0)["lemma_hop2"]["a_median"],
                   a_hop2_final=final["lemma_hop2"]["a_median"],
                   lev_hop2_final=final["lemma_hop2"]["leverage_median"],
                   acc_B_first=order["acc_B_first"], acc_B_after=order["acc_B_after"])
        row["route"] = _route(row)
        rows.append(row)
    return rows


def report():
    """The tables behind §5.2's explanation and understanding: one row per network, then the formation
    over training."""
    rows = network_rows()
    print("Per network at the end of training: the route; accuracy by number of hops; how "
          "often the answer follows")
    print("the cause moved (a), the intermediate moved alone (b), the shortcut moved alone "
          "(c); κ of the network")
    print("and of the second hop head's held value for (b); recombination (two hops on unseen "
          "structures; for the")
    print("shortcut networks, on contexts without shortcuts); patching the first hop head's "
          "output from (a); the")
    print("second hop head's attention (untrained, final) and leverage; two-hop accuracy with "
          "B's statement first")
    print("or after; the largest deviation from the mixing form at the second hop head over training.")
    def number(v, nd=2):
        """A value to nd decimals, '–' for None."""
        return "–" if v is None else f"{v:.{nd}f}"

    show(["network", "route", "acc 1/2/3", "follow a/b/c", "κ net b", "κ hop2 b", "recombined", "patched→C'",
          "a hop2 0→end", "lev", "B first/after", "lemma dev"],
         [[r["net"], r["route"], f"{number(r['acc1'])}/{number(r['acc2'])}/{number(r['acc3'])}",
           f"{number(r['a_follow'])}/{number(r['b_follow'])}/{number(r['c_follow_sc'])}",
           number(r["kappa_net_b"]),
           number(r["kappa_hop2_b"]),
           number(r["recomb_nosc2"] if r["family"].startswith("shortcut") else r["recomb_func2"]),
           f"{number(r['patch_hop2_toCp'])} / {number(r['patch_pred_Cp'])}",
           f"{number(r['a_hop2_init'], 3)}→{number(r['a_hop2_final'])}",
           number(r["lev_hop2_final"], 3), f"{number(r['acc_B_first'])}/{number(r['acc_B_after'])}",
           f"{r['lemma_dev']:.1e}"]
          for r in rows])
    print("\nFormation (one seed per kind): one- and two-hop accuracy and the largest "
          "attention of a first hop,")
    print("second hop, bridge and shortcut head, by checkpoint.")
    for network in NETS:
        if network[3] != 0 or network[2] != 3 or network[1] != "attn":
            continue
        print(f"-- {T.tag(*network)}")
        for step in T.CKPTS:
            d = _measurement(network, step)
            heads = d["heads"]
            largest = {k: max(h.get(k, 0) for h in heads.values()) for k in ("hop1", "hop2", "pre", "sc")}
            print(f"  {step:6d}  acc1 {d['onehop']['acc1']:.2f}  acc2 {d['acc']:.2f}  hop1 "
                  f"{largest['hop1']:.2f}  "
                  f"hop2 {largest['hop2']:.2f}  bridge {largest['pre']:.2f}  shortcut {largest['sc']:.2f}")


def figure(path):
    """Figure 8: through the intermediate, or around it."""
    from . import figures

    rows = network_rows()
    data = []
    for fam, label in FAMILIES:
        rs = [r for r in rows if r["family"] == fam]
        data.append((label, fam.startswith("shortcut"), {
            "acc2": [r["acc2"] for r in rs], "b_follow": [r["b_follow"] for r in rs],
            "c_follow_sc": [r["c_follow_sc"] for r in rs if r["c_follow_sc"] is not None],
            "recomb": [r["recomb_nosc2"] if fam.startswith("shortcut") else r["recomb_func2"] for r in rs]}))
    figures.through_around(data, path)


# ------------------------------------------------------------------ the notebook's summary
# One line per claim of §5.2 (Explanation and understanding), from the same rows as report()
# (network_rows).

CHAINED = ("chain at the question", "carried back from B")  # the two routes through the intermediate
PATCHED_FULLY, PATCHED_PARTLY = 0.8, 0.3  # patching moves the second head and the answer fully, partly
SATURATED_OPEN = 0.95  # a hop head's attention on its target at least this: saturated open (it selects)
ONE_HOP_FORMED, TWO_HOPS_FORMED = 0.95, 0.5  # accuracy at which one hop, two hops count as answered


def summary():
    """Print the notebook's summary of §5.2's explanation and understanding."""
    rows = network_rows()
    lines = [_depth_lines(rows), _through_line(rows), _patching_lines(rows), _order_lines(rows),
             _second_head_line(rows), _shortcut_lines(rows), _recombination_lines(rows),
             _selecting_lines(rows),
             _formation_line(), _lemma_line(rows)]
    reports.print_summary(f"Experiment 8: two-hop questions, {len(rows)} networks of one to three seeds; "
                          f"chance 1/{D.N}", lines)


def _family(rows, *families):
    """The rows of the given families (such as 'chain_attn3')."""
    return [r for r in rows if r["family"] in families]


def _by_route(rows, *routes):
    """The rows whose route is one of the given."""
    return [r for r in rows if r["route"] in routes]


def _depth_lines(rows):
    """Accuracy by the number of hops and of layers (claim: each hop takes a layer)."""
    two, three = _family(rows, "chain_attn2"), _family(rows, "chain_attn3", "chain_mlp3")
    three_hops = {layers: reports.span([r["acc3"] for r in _family(rows, f"deep_attn{layers}")])
                  for layers in (3, 4)}
    return [f"Each hop takes a layer: 2 layers answer one hop {reports.span([r['acc1'] for r in two])}, two "
            f"hops {reports.span([r['acc2'] for r in two])};",
            f"  3 layers two hops {reports.span([r['acc2'] for r in three])}; three hops: 3 "
            f"layers {three_hops[3]}, "
            f"4 layers {three_hops[4]}"]


def _through_line(rows):
    """How often the answer follows the intermediate moved alone, against two-hop accuracy, in the networks
    that answer through it (claim: moving the intermediate alone moves the answer as often as they are
    right)."""
    chained = _by_route(rows, *CHAINED)
    return (f"Moving the intermediate alone moves the chained networks' answer "
            f"{reports.span([r['b_follow'] for r in chained])} "
            f"[accuracy {reports.span([r['acc2'] for r in chained])}]")


def _patching_lines(rows):
    """In the networks that chain at the question: how often patching the first hop head's output moves the
    second head and the answer, classed full (both at least 0.8), partial (at least 0.3) or hardly (claim:
    patching moves the second head, and the answer with it)."""
    classes = {"fully": [], "partly": [], "hardly": []}
    for r in _by_route(rows, "chain at the question"):
        values = (r["patch_hop2_toCp"], r["patch_pred_Cp"])
        name = ("fully" if min(values) >= PATCHED_FULLY else "partly" if min(values) >= PATCHED_PARTLY
                else "hardly")
        classes[name].append(values)
    parts = [f"{name} in {len(pairs)} ({reports.span([x for pair in pairs for x in pair])})"
             for name, pairs in classes.items() if pairs]
    return [f"Patching the first hop head moves the second head and the answer; of "
            f"{sum(map(len, classes.values()))} chaining at the question:",
            "  " + ", ".join(parts)]


def _order_lines(rows):
    """Two-hop accuracy with B's statement first or after A's, by route (claim: carrying the answer back from
    B fails more often when B's statement comes after; chaining at the question does not)."""
    back, question = _by_route(rows, "carried back from B"), _by_route(rows, "chain at the question")
    return [f"Carried back from B: accuracy {reports.span([r['acc_B_after'] for r in back])} "
            "when B's statement "
            f"comes after A's [{reports.span([r['acc_B_first'] for r in back])} first];",
            f"  chained at the question: {reports.span([r['acc_B_after'] for r in question])} "
            f"[{reports.span([r['acc_B_first'] for r in question])}]"]


def _second_head_line(rows):
    """κ of the second hop head's held value when the intermediate moves alone, where the network chains at
    the question (claim: the second head's attention and the value it copies follow the intermediate
    fully)."""
    question = _by_route(rows, "chain at the question")
    return (f"Chained at the question, the second head's held value follows the intermediate: κ "
            f"{reports.span([r['kappa_hop2_b'] for r in question])}")


def _shortcut_lines(rows):
    """With shortcut statements: how often the answer follows the cause, the intermediate alone and the
    shortcut alone (claim: given a shortcut, the networks answer around the intermediate)."""
    shortcut = _by_route(rows, "around (shortcut)")
    return [f"With shortcuts all {len(shortcut)} networks answer around it: the answer follows the cause "
            f"{reports.span([r['a_follow'] for r in shortcut])},",
            f"  the intermediate alone {reports.span([r['b_follow'] for r in shortcut])}, the shortcut alone "
            f"{reports.span([r['c_follow_sc'] for r in shortcut])}"]


def _recombination_lines(rows):
    """Two-hop accuracy of the shortcut networks without shortcut statements, and of the chained networks on
    structures never met in training (claim: test T2 separates the two)."""
    shortcut, chained = _by_route(rows, "around (shortcut)"), _by_route(rows, *CHAINED)
    return [f"Recombined: without shortcuts the shortcut networks answer two hops "
            f"{reports.span([r['recomb_nosc2'] for r in shortcut])} [chance 1/{D.N}];",
            f"  chained networks on unseen structures {reports.span([r['recomb_func2'] for r in chained])} "
            f"[accuracy {reports.span([r['acc2'] for r in chained])}]"]


def _selecting_lines(rows):
    """The second hop head's attention untrained and at the end, and its leverage, where the network chains at
    the question (claim: many hop heads end saturated open, the weight without leverage: they select)."""
    question = _by_route(rows, "chain at the question")
    saturated = [r for r in question if r["a_hop2_final"] >= SATURATED_OPEN]
    return [f"Hop heads select: the second hop head's attention "
            f"{reports.span([r['a_hop2_init'] for r in question], 3)} untrained, at least 0.95 at the end",
            f"  in {len(saturated)} of {len(question)} chaining at the question, leverage "
            f"{reports.span([r['lev_hop2_final'] for r in saturated], 3)}"]


def _first_step(network, accurate):
    """The first checkpoint of a network at which accurate(measurement) holds, and that measurement."""
    return next(((step, _measurement(network, step)) for step in T.CKPTS
                 if accurate(_measurement(network, step))),
                (None, None))


def _formation_line():
    """In three layers, seed 0: the step at which one hop, then two hops, are first answered (claim: one hop
    forms first, two hops later; with shortcuts both together)."""
    chain, shortcut = ("chain", "attn", 3, 0), ("shortcut", "attn", 3, 0)
    if chain not in NETS or shortcut not in NETS:
        return "Formation: not run"
    one_step, one = _first_step(chain, lambda d: d["onehop"]["acc1"] >= ONE_HOP_FORMED)
    two_step, two = _first_step(chain, lambda d: d["acc"] >= TWO_HOPS_FORMED)
    both_step, both = _first_step(shortcut, lambda d: min(d["onehop"]["acc1"], d["acc"]) >= ONE_HOP_FORMED)
    if None in (one_step, two_step, both_step):
        return "Formation: one hop, two hops or the shortcut never answered (one hop 0.95, two hops 0.5)"
    return [f"Formation (3 layers, seed 0): one hop {one['onehop']['acc1']:.2f} at "
            f"{one_step:,} steps, two hops "
            f"{two['acc']:.2f} at {two_step:,};",
            f"  with shortcuts both at {both_step:,}"]


def _lemma_line(rows):
    """The second hop head's largest deviation from the mixing lemma's form over training (Appendix C: every
    hop head keeps the lemma's form)."""
    return (f"The second hop head keeps the lemma's form at every checkpoint: deviation ≤ "
            f"{reports.tiny(max(r['lemma_dev'] for r in rows))}")
