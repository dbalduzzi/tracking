"""Experiment 1, attention and knowing come apart (§6.1, "Attention and knowing come apart"; Appendix C).

Every head of Experiment 1's networks is placed on two axes: its attention, by the induction score (the
attention from a trigger to its earlier continuations), and its knowing, by how far its centre tracks the
cause (Definition 3, measured in the head's own input space through its value map, κ_E;
induction/knowing.py).
If attention on the right items fixed knowing, every head with an induction pattern would track and no head
without one would. Instead:
  - the induction heads on their own rule (fixed, noisy, drifting) attend to the trigger's continuations and
    their centres track (κ_E agrees there with the held value decoded from attention);
  - run on the rule without repeats, the same heads keep their induction pattern, but their centres move against
    the change;
  - with the value map made blind to the continuation's identity, attention, and the held value decoded from
    it, are unchanged, but the frame no longer applies along the cause: the head does not know the
    continuation, and with every induction head so treated the network does not either;
  - in the shared world (induction/shared.py), where every trigger shares one continuation, the first-layer
    heads have no induction pattern, yet their centres track it, trained or untrained.

run() trains the shared world's networks (exp1/shared_train, exp1/shared_models) and caches every measurement
(exp1/attention_knowing); report() prints the full tables; summary() prints the notebook's one line per claim;
figure() draws the figure (attention against knowing, and the network's κ with the value maps altered).
"""

import numpy as np

from . import reports, settings
from .exp1_induction import NAMES, STEPS
from .induction import knowing, shared
from .tables import show

RULES = ("stable", "noisy", "drift")  # the rules with an induction head
TRANSFER = ("antirep3", "alternate")  # the test rules for the fixed and noisy rules' heads
SEEDS = settings.by_mode((0, 1, 2), (0,))  # attention-only seeds of Experiment 1
SHARED_SEEDS = settings.by_mode((0, 1), (0,))
SURGERIES = ("none", "wv", "wvall")
SURGERY_NAMES = dict(none="intact", wv="induction head's value map blind",
                     wvall="every induction head's value map blind")
COVERAGE_MIN = knowing.COVERAGE_MIN
TRACKS = 0.5  # a centre tracks where κ > 0.5; 'right items' where the induction score is ≥ 0.5


def networks():
    """Experiment 1's networks measured here: (rule, arch, seed), attention-only seeds and the MLP seed 0."""
    out = [(rule, "attn", seed) for rule in RULES for seed in SEEDS]
    if not settings.FAST:
        out += [(rule, "mlp", 0) for rule in RULES]
    return out


def jobs():
    """Every measurement: (cond, arch, seed, steps, step, seqs, surgery)."""
    out = []
    for rule, arch, seed in networks():
        out += [(rule, arch, seed, STEPS, STEPS, rule, surgery) for surgery in SURGERIES]
        out.append((rule, arch, seed, STEPS, 0, rule, "none"))
        if rule in ("stable", "noisy"):
            out += [(rule, arch, seed, STEPS, STEPS, seqs, "none") for seqs in TRANSFER]
    for seed in SHARED_SEEDS:
        out += [("shared", "attn", seed, STEPS, step, "shared", "none") for step in (STEPS, 0)]
    return out


def run():
    """Train the shared world's networks and measure what the cache lacks."""
    settings.run_tasks(shared.train, [(seed, STEPS) for seed in SHARED_SEEDS], "exp1/shared_train")
    settings.run_tasks(knowing.measure, jobs(), "exp1/attention_knowing")


# ------------------------------------------------------------------ loading the cached measurements

def _load(cond, arch, seed, step, seqs, surgery="none"):
    """One cached measurement."""
    return settings.load("exp1/attention_knowing", cond, arch, seed, STEPS, step, seqs, surgery)


def _head(r, l, h):
    """One head's numbers in a measurement: attention (ind, newest, bag, prefix, age r) and knowing (κ_E and
    its coverage; κ_E2 and its coverage, scale and κ with that scale; κ of the decoded held value, over the
    trigger's continuations and over every continuation)."""
    key = f"{l}.{h}"
    e, e2 = r["kappa_E"][key], r["kappa_E2"].get(key, {})
    k = r["kappa"]
    return dict(ind=r["induction"][l][h], newest=r["newest"][l][h], bag=r["bag"][l][h],
                prefix=r["prefix"][str(l)][h], age_r=r["profiles"].get(key, {}).get("r"),
                kE=e["k"], cov=e["coverage"], kE2=e2.get("k"), cov2=e2.get("coverage"),
                scale2=e2.get("scale"), ks2=e2.get("ks"),
                dec=k.get(f"dec_{key}", {}).get("k"), decall=k.get(f"decall_{key}", {}).get("k"))


def _ih(r):
    """The induction head's numbers: the second-layer head with the highest induction score (intact)."""
    return _head(r, len(r["induction"]) - 1, r["ih"])


def _net(r, name="net"):
    """κ of the network's prediction ('net'), of the optimum's ('opt') or of the optimal held value
    ('opt_centre')."""
    return r["kappa"].get(name, {}).get("k")


def _known(x, field="kE", cov="cov"):
    """κ where the frame applies along the cause (coverage ≥ COVERAGE_MIN), else None."""
    return x[field] if x[cov] is not None and x[cov] >= COVERAGE_MIN else None


def _cell(x):
    """The head's cell: right items or diffuse; tracks, does not track, or no frame along the cause."""
    attention = "right items" if x["ind"] >= TRACKS else "diffuse"
    if x["cov"] is None or x["cov"] < COVERAGE_MIN:
        return attention + ", frame off the cause"
    return attention + (", tracks" if x["kE"] > TRACKS else ", does not track")


def _kappa_text(x, field="kE", cov="cov"):
    """κ as text, 'off' where the frame does not apply along the cause."""
    if x[field] is None:
        return "–"
    return f"{x[field]:.2f}" if x[cov] is not None and x[cov] >= COVERAGE_MIN else "off"


# ------------------------------------------------------------------ the full tables

def report():
    """The tables behind the paragraph "Attention and knowing come apart"."""
    _induction_head_table()
    _surgery_table()
    _shared_table()
    _all_heads_table()


def _induction_head_table():
    """Per network and condition, the induction head: attention (induction score, newest, prefix, age r) and
    knowing (κ_E with coverage, κ_E2, the decoded held value), the network's κ [the optimum's], the
    cell."""
    print("The induction head (IH: the second-layer head with the highest induction score), per network and "
          "condition.")
    print("Attention: induction score, attention on the newest earlier continuation, prefix matching, "
          "attention by age")
    print("against the optimal coefficients (r). Knowing: κ_E, Definition 3 through the value map (off: "
          f"coverage < {COVERAGE_MIN}),")
    print("its coverage, κ_E2 (input response from the newest item's replays), κ of the held value decoded "
          "from attention;")
    print("κ of the network [the optimum], of the optimal held value; the cell (right items: induction "
          "score "
          "≥ 0.5; tracks: κ_E > 0.5).")
    rows = []
    for rule, arch, seed in networks():
        conditions = [(STEPS, rule, s) for s in SURGERIES] + [(0, rule, "none")]
        if rule in ("stable", "noisy"):
            conditions += [(STEPS, seqs, "none") for seqs in TRANSFER]
        for step, seqs, surgery in conditions:
            r = _load(rule, arch, seed, step, seqs, surgery)
            x = _ih(r)
            label = ("untrained" if step == 0 else NAMES[seqs] + " sequences" if seqs != rule
                     else SURGERY_NAMES[surgery])
            kE2 = _kappa_text(x, "kE2", "cov2") if x["cov2"] is not None else "–"
            rows.append([f"{NAMES[rule]} {arch} s{seed}", label, x["ind"], x["newest"], x["prefix"],
                         x["age_r"], _kappa_text(x), x["cov"], kE2, x["dec"],
                         f"{_net(r):.2f} [{_net(r, 'opt'):.2f}]", _net(r, "opt_centre"), _cell(x)])
    show(["network", "condition", "ind", "newest", "prefix", "age r", "κ_E", "cover", "κ_E2", "κ dec",
          "κ net [opt]", "κ opt held", "cell"], rows)


def _surgery_table():
    """Per network: the surgery's rank and heads, the largest change of any attention, and κ of the network
    and of the IH's decoded held value, intact and with the value maps altered."""
    print("\nValue-map surgery: the token-identity subspace (rank) projected out of the value map of the IH "
          "('wv') or of every")
    print("second-layer head with induction score ≥ 0.5 ('wvall'); the largest change of any attention; "
          "κ of the network and of")
    print("the IH's decoded held value, intact / wv / wvall; the IH's coverage of the cause, intact / wv / "
          "wvall (κ_E2's in brackets).")
    rows = []
    for rule, arch, seed in networks():
        rs = [_load(rule, arch, seed, STEPS, rule, s) for s in SURGERIES]
        xs = [_ih(r) for r in rs]
        cover = " / ".join(f"{x['cov']:.2f}" + (f" [{x['cov2']:.2f}]" if x["cov2"] is not None else "")
                           for x in xs)
        rows.append([f"{NAMES[rule]} {arch} s{seed}", rs[1]["surgery_rank"],
                     ",".join(str(h) for h in rs[2]["surgery_heads"]),
                     reports.tiny(max(rs[1]["att_max_change"], rs[2]["att_max_change"])),
                     " / ".join(f"{_net(r):.2f}" for r in rs), " / ".join(f"{x['dec']:.2f}" for x in xs),
                     cover])
    show(["network", "rank", "wvall heads", "Δ attention", "κ net", "κ dec (IH)", "coverage"], rows)


def _shared_table():
    """The shared world: the network's κ [the optimum's] and loss, and every head's attention and knowing."""
    print("\nThe shared world (every trigger shares one continuation; each continuation is it with "
          f"probability {shared.P_SHARED}).")
    print("Per network: κ of the network [the optimum]; the test loss at the end of training. Per head: "
          "induction score, attention")
    print("on the newest and on other triggers' continuations ('bag'); κ_E and coverage; κ_E2, its "
          "coverage, "
          "fitted scale and κ")
    print("with that scale; κ of the held value decoded over the trigger's continuations and over every "
          "continuation.")
    rows = []
    for seed in SHARED_SEEDS:
        loss = settings.load("exp1/shared_train", seed, STEPS)["hist"][-1][1]
        for step in (STEPS, 0):
            r = _load("shared", "attn", seed, step, "shared")
            print(f"  seed {seed}, {'trained' if step else 'untrained'}: κ net {_net(r):.2f} "
                  f"[{_net(r, 'opt'):.2f}]" + (f"; test loss {loss:.3f}" if step else ""))
            for l in range(len(r["induction"])):
                for h in range(len(r["induction"][0])):
                    x = _head(r, l, h)
                    rows.append([f"s{seed} {'trained' if step else 'untrained'}", f"{l}.{h}", x["ind"],
                                 x["newest"], x["bag"], _kappa_text(x), x["cov"], x["kE2"], x["cov2"],
                                 x["scale2"], x["ks2"], x["dec"], x["decall"], _cell(x)])
    show(["network", "head", "ind", "newest", "bag", "κ_E", "cover", "κ_E2", "cover2", "scale", "κ_s",
          "κ dec", "κ dec all", "cell"], rows)


def _all_heads_table():
    """Every head of every intact network on its own rule, trained and untrained: induction score / κ_E /
    coverage."""
    print("\nEvery head, intact, on its own rule (trained and untrained): induction score / κ_E (off: "
          f"coverage < {COVERAGE_MIN}) / coverage.")
    for rule, arch, seed in networks():
        for step in (STEPS, 0):
            r = _load(rule, arch, seed, step, rule)
            cells = [f"{l}.{h} {x['ind']:.2f}/{_kappa_text(x)}/{x['cov']:.2f}"
                     for l in range(len(r["induction"])) for h in range(len(r["induction"][0]))
                     for x in [_head(r, l, h)]]
            print(f"  {NAMES[rule]} {arch} s{seed} {'trained' if step else 'untrained'}:")
            print("    " + "  ".join(cells[:4]))
            print("    " + "  ".join(cells[4:]))


# ------------------------------------------------------------------ the notebook's summary

def summary():
    """Print the notebook's summary of "Attention and knowing come apart"."""
    trained = networks()
    lines = [_own_rule_lines(trained), _no_repeat_lines(trained), _surgery_lines(trained), _shared_lines()]
    header = "Experiment 1, attention against knowing: the induction head (IH); a–b over networks"
    reports.print_summary(header, lines)


def _own_rule_lines(trained):
    """Intact IHs on their own rule: induction score, coverage; κ of the centre against the decoded held value
    (claim: attention on the right items and a centre that tracks; κ_E agrees with the decoded held value)."""
    intact = {rule: [_ih(_load(r, a, s, STEPS, r)) for r, a, s in trained if r == rule] for rule in RULES}
    every = [x for xs in intact.values() for x in xs]
    parts = [f"{NAMES[rule]} {reports.span([x['kE'] for x in xs])} [{reports.span([x['dec'] for x in xs])}]"
             for rule, xs in intact.items()]
    return [f"Own rule ({len(every)} networks): induction score {reports.span([x['ind'] for x in every])}; "
            f"coverage of the cause {reports.span([x['cov'] for x in every])}",
            f"  κ of the centre [held value decoded from attention]: {parts[0]},",
            "  " + ", ".join(parts[1:])]


def _no_repeat_lines(trained):
    """The fixed and noisy IHs on no-repeat and alternating sequences (claim: the induction pattern stays, the
    centre moves against the change)."""
    rows = {seqs: [_load(r, a, s, STEPS, seqs) for r, a, s in trained if r in ("stable", "noisy")]
            for seqs in TRANSFER}
    norep, alt = rows["antirep3"], rows["alternate"]
    return [f"Fixed and noisy IHs, the rule without repeats ({len(norep)} networks): induction score "
            f"{reports.span([_ih(r)['ind'] for r in norep])},",
            f"  coverage {reports.span([_ih(r)['cov'] for r in norep])}; κ of the centre "
            f"{reports.span([_ih(r)['kE'] for r in norep])}: it moves against the change",
            f"  network κ {reports.span([_net(r) for r in norep])} "
            f"[{reports.span([_net(r, 'opt') for r in norep])}]; alternating: centre "
            f"{reports.span([_ih(r)['kE'] for r in alt])}, network "
            f"{reports.span([_net(r) for r in alt])} [{reports.span([_net(r, 'opt') for r in alt])}]"]


def _surgery_lines(trained):
    """The value map made blind to identity (claim: attention and the decoded held value unchanged, the frame
    off the cause; with every IH treated the network does not track)."""
    rs = [[_load(r, a, s, STEPS, r, sg) for sg in SURGERIES] for r, a, s in trained]
    change = max(max(v[1]["att_max_change"], v[2]["att_max_change"]) for v in rs)
    shift = max(max(abs(_ih(v[1])[k] - _ih(v[0])[k]) for k in ("ind", "dec")) for v in rs)
    ranks = ", ".join(str(rank) for rank in sorted({v[1]["surgery_rank"] for v in rs}))
    lines = [f"IH's value map blind to identity (rank {ranks}): largest change of any attention "
             f"{reports.tiny(change)};",
             f"  induction score and κ of the decoded held value change by at most {reports.tiny(shift)};",
             f"  coverage of the cause {reports.span([_ih(v[1])['cov'] for v in rs])}: the frame does not "
             "apply along it",
             "  κ of the network, intact → IH treated → every IH treated:"]
    for rule in RULES:
        vs = [v for v, (r, a, s) in zip(rs, trained) if r == rule]
        kappas = [reports.span([_net(v[k]) for v in vs]) for k in range(3)]
        lines.append(f"    {NAMES[rule]} " + " → ".join(kappas))
    return lines


def _shared_lines():
    """The shared world (claim: first-layer heads with no induction pattern, trained or untrained, track the
    shared continuation)."""
    trained = [_load("shared", "attn", s, STEPS, "shared") for s in SHARED_SEEDS]
    untrained = [_load("shared", "attn", s, 0, "shared") for s in SHARED_SEEDS]

    def heads(rs, layer):
        return [_head(r, layer, h) for r in rs for h in range(len(r["induction"][0]))]

    first, first0, second = heads(trained, 0), heads(untrained, 0), heads(trained, 1)

    def span(xs, field):
        return reports.span([x[field] for x in xs])

    return [f"Shared world (every trigger shares one continuation; {len(SHARED_SEEDS)} seeds): network κ "
            f"{reports.span([_net(r) for r in trained])} "
            f"[{reports.span([_net(r, 'opt') for r in trained])}];",
            f"  induction score of every head {span(first + second, 'ind')}",
            f"  first-layer heads, trained: κ of the centre {span(first, 'kE')} "
            f"(coverage {span(first, 'cov')});",
            f"  untrained: induction score {span(first0, 'ind')}, κ of the centre {span(first0, 'kE')}",
            f"  their held value decoded over the trigger's own continuations {span(first, 'dec')}, over all "
            f"{span(first, 'decall')}",
            f"  second layer overshoots: κ {span(second, 'kE')} (newest item's replays "
            f"{span(second, 'kE2')}, scale {reports.span([x['scale2'] for x in second], 1)})"]


# ------------------------------------------------------------------ the figure

def figure(path):
    """Attention against knowing: (a) every measured head by its induction score and κ of its centre, (b) κ
    of the network and of the IH's decoded held value with the value maps altered (figures.py)."""
    from . import figures

    groups = dict(own=[], norepeat=[], blind=[], shared=[], shared0=[])
    for rule, arch, seed in networks():
        x = _ih(_load(rule, arch, seed, STEPS, rule))
        groups["own"].append((x["ind"], x["kE"]))
        if rule in ("stable", "noisy"):
            x = _ih(_load(rule, arch, seed, STEPS, "antirep3"))
            groups["norepeat"].append((x["ind"], x["kE"]))
        x = _ih(_load(rule, arch, seed, STEPS, rule, "wv"))
        groups["blind"].append((x["ind"], _known(x)))
    for seed in SHARED_SEEDS:
        for step, name in ((STEPS, "shared"), (0, "shared0")):
            r = _load("shared", "attn", seed, step, "shared")
            first_layer = [_head(r, 0, h) for h in range(len(r["induction"][0]))]
            groups[name] += [(x["ind"], x["kE"]) for x in first_layer]
    network = {}
    for rule in RULES:
        rs = [[_load(r, a, s, STEPS, r, sg) for sg in SURGERIES] for r, a, s in networks() if r == rule]
        network[NAMES[rule]] = dict(net=[[_net(r) for r in v] for v in rs], dec=[[_ih(r)["dec"] for r in v]
                                                                               for v in rs])
    figures.attention_knowing(groups, network, path)
