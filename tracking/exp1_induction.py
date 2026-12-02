"""Experiment 1 (§6.1, Figure 4; Appendix C): induction heads expect the pattern to persist (in occurrence
time).

Small two-layer transformers, attention-only or with multilayer perceptrons, predict the token after each
trigger in sequences of random tokens; each trigger's continuation follows a rule in occurrence time
(induction/data.py). Every second-layer head has the mixing lemma's form from initialisation; at the phase
change the induction head's centre comes to track the trigger's continuation. The same measurements on
Pythia and Qwen are in pretrained/ (run behind settings.PRETRAINED); this module reports them too.

How far a head's centre tracks is measured through its value map, in its own input (κ_E,
induction/valuespace.py, cached as exp1/valuespace; pretrained/valuespace.py for Pythia and Qwen): the
primary measure. The held value decoded from attention (measure.py's centre_h<h>), read as a distribution
over the tokens the trigger's older continuations carry, is kept beside it as the secondary measure: the
cause changes those tokens, so a head that spreads its attention over them has a decoded value that moves
with the cause whatever its value map passes.

run() trains the networks and caches every measurement (exp1/train, exp1/measure, exp1/lemma, exp1/weigh,
...); report() and report_pretrained() print the full tables behind the paper's statements; summary() and
summary_pretrained() print the notebook's one line per claim; figure_frame() and figure_weights() draw
Figure 4's two parts.
"""

import numpy as np

from . import reports, settings
from .induction import measure, train, valuespace, weigh
from .tables import seed_range, show

RULES = ("stable", "noisy", "drift", "alternate", "antirep3")
NAMES = dict(stable="fixed", noisy="noisy", drift="drifting", alternate="alternating", antirep3="no repeat",
             driftvar="drifting, spacing varied", antirep="no repeat over 32 (control)",
             shuffled="shuffled (control)")
STEPS = settings.by_mode(6000, 600)
FORMING_RULES = ("stable", "noisy", "drift")  # the rules under which an induction head forms
FORMING_SEEDS = settings.by_mode((0, 1, 2, 3, 4), (0,))  # their attention-only seeds
SEEDS = settings.by_mode((0, 1, 2), (0,))  # the seeds of the rules where copying hurts
FIGURE_SEEDS = (0, 1, 2)  # the seeds Figure 4 shows (the paper's copy)
NOT_FORMED = settings.by_mode({("stable", 4)}, set())
"""Attention-only runs (rule, seed) in which no induction head formed within the training run; they are left
out of the statements about formed heads (the final checkpoint, the ablations, attention by age)."""
ARCHS = ("attn", "mlp")


def seeds_of(rule):
    """The attention-only seeds of a rule: five where a head forms, three where copying hurts."""
    return FORMING_SEEDS if rule in FORMING_RULES else SEEDS


def runs():
    """Every network of the experiment: (rule, arch, seed, steps)."""
    out = [(rule, "attn", seed, STEPS) for rule in RULES for seed in seeds_of(rule)]
    if not settings.FAST:
        out += [(rule, "attn", 10, 20000) for rule in ("alternate", "antirep3")]  # the longer runs
        out += [(rule, "mlp", 0, STEPS) for rule in RULES]
        out += [("driftvar", "attn", seed, STEPS) for seed in (0, 1)]
        out += [(rule, "attn", 0, STEPS) for rule in ("antirep", "shuffled")]  # controls
    return out


def run():
    """Train what is missing, then measure it; every result is cached."""
    networks = runs()
    settings.run_tasks(train.train, networks, "exp1/train")
    settings.run_tasks(measure.linear_weights, sorted({(rule,) for rule, *_ in networks}),
                       "exp1/linear_weights")
    jobs = [(rule, arch, seed, steps, step) for rule, arch, seed, steps in networks
            for step in train.checkpoints(steps)]
    settings.run_tasks(measure.measure, jobs, "exp1/measure")
    settings.run_tasks(valuespace.measure, [job for job in jobs if job[0] != "shuffled"], "exp1/valuespace")
    settings.run_tasks(measure.lemma_over_training, networks, "exp1/lemma")
    settings.run_tasks(weigh.classify, networks, "exp1/weigh")
    finals = [(rule, arch, seed, steps) for rule, arch, seed, steps in networks
              if rule in RULES and steps == STEPS]
    settings.run_tasks(measure.previous_token, finals, "exp1/previous_token")
    spaced = [(rule, "attn", seed, STEPS) for rule in ("drift", "driftvar") for seed in (0, 1)
              if (rule, "attn", seed, STEPS) in networks]
    settings.run_tasks(measure.spacing, spaced, "exp1/spacing")
    settings.run_tasks(measure.baselines, [(rule,) for rule in RULES], "exp1/baselines")


# ------------------------------------------------------------------ loading the cached measurements

def _measurement(rule, arch, seed, step):
    """The cached measurement of one checkpoint of a run (induction/measure.py's `measure`)."""
    steps = next(n for r, a, s, n in runs() if (r, a, s) == (rule, arch, seed))
    return settings.load("exp1/measure", rule, arch, seed, steps, step)


def _kappa_value(r, name, lag, field="k"):
    """One κ of a measurement: the response `name` (such as 'net' or 'centre_h2') at the cause `lag`, raw
    ('k') or with a fitted scale ('ks'); None where it was not measured."""
    entry = r.get("kappa", {}).get(name, {}).get(str(lag)) if lag is not None else None
    return None if entry is None else entry[field]


def _profile(r, h, n=6, which="head"):
    """Head h's attention by age among n earlier continuations (newest first), normalised to sum to one;
    which='opt' gives the optimal linear coefficients instead. None where not measured."""
    for row in r["heads"][str(h)]["profiles"]:
        if row["n"] == n and row[which] is not None:
            coefficients = np.array(row[which])
            total = coefficients.sum()
            return (coefficients / total).tolist() if total > 0 else coefficients.tolist()
    return None


def _shape_r(r, h):
    """The correlation of the head's attention by age with the optimal linear coefficients (where these are
    positive), pooled over 3 to 10 earlier continuations."""
    xs, ys = [], []
    for row in r["heads"][str(h)]["profiles"]:
        if 3 <= row["n"] <= 10 and row["opt"] is not None:
            optimal, head = np.array(row["opt"]), np.array(row["head"])
            if (optimal < -1e-3).any() or optimal.sum() <= 0:
                continue
            xs += list(head / head.sum())
            ys += list(optimal / optimal.sum())
    return float(np.corrcoef(xs, ys)[0, 1]) if len(xs) > 4 and np.std(ys) > 1e-9 else None


def _group(rule, arch):
    """The (seed, steps) of the runs of one rule and architecture trained for STEPS."""
    return [(seed, steps) for r, a, seed, steps in runs() if (r, a) == (rule, arch) and steps == STEPS]


def _formed(rule, arch):
    """The same, without the runs in which no induction head formed (NOT_FORMED)."""
    return [(seed, steps) for seed, steps in _group(rule, arch)
            if arch != "attn" or (rule, seed) not in NOT_FORMED]


def _figure_group(rule, arch):
    """The (seed, steps) Figure 4 shows: those of FIGURE_SEEDS."""
    return [(seed, steps) for seed, steps in _group(rule, arch) if seed in FIGURE_SEEDS]


def _score(r):
    """The IH's induction score in one measurement."""
    return r["induction"][-1][r["ih"]]


def _gain(r):
    """The IH's gain a_τ: its mean attention on the newest earlier continuation."""
    return r["heads"][str(r["ih"])]["a_new_mean"]


def _held_kappa(r, rule):
    """κ of the IH's held value decoded from attention, at the rule's lag for the held value (the secondary
    measure)."""
    return _kappa_value(r, "centre_h" + str(r["ih"]), measure.LAG[rule][1])


def _value_space(r):
    """The value-space measurement (induction/valuespace.py) of the checkpoint of measurement r."""
    steps = next(n for c, a, s, n in runs() if (c, a, s) == (r["cond"], r["arch"], r["seed"]))
    return settings.load("exp1/valuespace", r["cond"], r["arch"], r["seed"], steps, r["step"])


def _centre_kappa(r, field="k"):
    """κ of the IH's centre through its value map (κ_E, the primary measure), at the rule's lag for the held
    value; field 'cov' gives its coverage of the cause."""
    entry = _value_space(r)["heads"][f"{len(r['induction']) - 1}.{r['ih']}"]["E"]
    return None if entry is None else entry[field]


# ------------------------------------------------------------------ the full tables

def report():
    """The tables behind §6.1 for the small networks (seed ranges, the optimum in brackets)."""
    _final_table()
    _over_training_tables()
    _lemma_table()
    _ablation_table()
    _previous_token_lines()
    _by_age_lines_full()
    if not settings.FAST:
        _spacing_lines()
        _copying_hurts_table()
        _baseline_lines()


def _final_table():
    """At the final checkpoint, per rule and architecture: the loss, the IH's score, gain and saturation, its
    attention by age against the optimum, and κ of its held value, its output, the network and what it
    writes."""
    print("Final checkpoint. IH: the second-layer head with the highest induction score. κ "
          "(Definitions 1, 3),")
    print("raw: the IH's centre through its value map (κ_E) [the optimal held value] and its coverage of "
          "the cause;")
    print("the IH's held value decoded from attention; the IH's decoded prediction; the network [the "
          "optimum].")
    rows = []
    for rule in RULES + ("driftvar",):
        for arch in ARCHS:
            rs = [_measurement(rule, arch, seed, steps) for seed, steps in _formed(rule, arch)]
            if not rs:
                continue
            lag_next, lag_held = measure.LAG[rule]
            ih_heads = [r["heads"][str(r["ih"])] for r in rs]
            rows.append([
                NAMES[rule], arch, len(rs),
                f"{seed_range([r['nll_net'] for r in rs])} [{seed_range([r['nll_opt'] for r in rs])}]",
                seed_range([_score(r) for r in rs]),
                seed_range([h["a_new_mean"] for h in ih_heads]),
                seed_range([h["sat_closed"] for h in ih_heads]),
                seed_range([_shape_r(r, r["ih"]) for r in rs]),
                f"{seed_range([_centre_kappa(r) for r in rs])} "
                f"[{seed_range([_kappa_value(r, 'opt_centre', lag_held) for r in rs])}]",
                seed_range([_centre_kappa(r, "cov") for r in rs]),
                seed_range([_kappa_value(r, 'centre_h' + str(r['ih']), lag_held) for r in rs]),
                seed_range([_kappa_value(r, "out_h" + str(r["ih"]), lag_next) for r in rs]),
                f"{seed_range([_kappa_value(r, 'net', lag_next) for r in rs])} "
                f"[{seed_range([_kappa_value(r, 'opt', lag_next) for r in rs])}]",
                seed_range([_kappa_value(r, f"dla_L1h{r['ih']}", lag_next, 'ks') for r in rs]),
                seed_range([_kappa_value(r, "dla_all", lag_next, "ks") for r in rs])])
    show(["rule", "arch", "n", "loss net [opt]", "IH score", "a_new", "closed", "profile r",
          "κ_E centre [opt]", "cover", "κ dec held", "κ IH out", "κ net [opt]", "κ_s IH writes",
          "κ_s all write"], rows)


def _over_training_tables():
    """Per rule, attention-only, at every checkpoint: the IH's score and gain, κ of its held value and of the
    network, the optimum's κ and the loss gap."""
    print("\nOver training (attention-only; seed ranges): the IH's induction score, its gain a_new, "
          "κ of its centre through")
    print("its value map (κ_E) and of its held value decoded from attention, κ of the network, and the "
          "optimum's κ (held value /")
    print("prediction).")
    for rule in RULES + ("driftvar",):
        group = _formed(rule, "attn")
        if not group:
            continue
        lag_next, lag_held = measure.LAG[rule]
        rows = []
        for step in train.checkpoints(STEPS):
            rs = [_measurement(rule, "attn", seed, step) for seed, steps in group]
            rows.append([step, seed_range([_score(r) for r in rs]),
                         seed_range([_gain(r) for r in rs], 3),
                         seed_range([_centre_kappa(r) for r in rs]),
                         seed_range([_kappa_value(r, "centre_h" + str(r["ih"]), lag_held) for r in rs]),
                         seed_range([_kappa_value(r, "net", lag_next) for r in rs]),
                         f"{seed_range([_kappa_value(r, 'opt_centre', lag_held) for r in rs])} / "
                         f"{seed_range([_kappa_value(r, 'opt', lag_next) for r in rs])}",
                         seed_range([r["nll_net"] - r["nll_opt"] for r in rs])])
        print(f"-- {NAMES[rule]}")
        show(["step", "IH score", "a_new", "κ_E centre", "κ dec held", "κ net", "κ opt", "loss gap"], rows)
    _not_formed_lines()


def _not_formed_lines():
    """The runs in which no induction head formed (NOT_FORMED, left out of the tables of formed heads): the
    largest induction score over training, and the loss and κ at the end; where cached, the same run continued
    to twice the steps (post hoc)."""
    for rule, seed in sorted(NOT_FORMED):
        rs = [_measurement(rule, "attn", seed, step) for step in train.checkpoints(STEPS)]
        final, (lag_next, lag_held) = rs[-1], measure.LAG[rule]
        print(f"-- {NAMES[rule]}, seed {seed}: no induction head formed within {STEPS:,} steps (left out of "
              f"the tables of formed heads): largest induction score {max(_score(r) for r in rs):.2f};")
        print(f"   at the end loss {final['nll_net']:.2f} [{final['nll_opt']:.2f}], κ of the IH's centre "
              f"{_centre_kappa(final):.2f} (decoded held value {_held_kappa(final, rule):.2f}), κ of the "
              f"network {_kappa_value(final, 'net', lag_next):.2f}")
        longer = 2 * STEPS
        if settings.cached("exp1/measure", rule, "attn", seed, longer, longer):
            later = [(step, settings.load("exp1/measure", rule, "attn", seed, longer, step))
                     for step in train.checkpoints(longer) if step > STEPS]
            print(f"   the same run continued to {longer:,} steps (post hoc): induction score "
                  + ", ".join(f"{_score(r):.2f} at {step:,}" for step, r in later)
                  + f"; loss {later[-1][1]['nll_net']:.2f}")


def _lemma_table():
    """Per run: the largest and median deviation from the mixing lemma's form, and the largest move with μ
    once the newest continuation's value is set to the held value, over every checkpoint and head."""
    print("\nThe mixing lemma in occurrence time, every checkpoint (step 0 included) and "
          "every second-layer head:")
    print("the largest relative deviation of the output from v<τ + a_τ(μ)(v_τ − v<τ), μ in −4..4; "
          "and its largest move")
    print("with μ once the newest continuation's value is set to H.")
    rows = []
    for rule, arch, seed, steps in runs():
        lemma = settings.load("exp1/lemma", rule, arch, seed, steps)
        heads = [h for at_step in lemma["per_step"].values() for h in at_step["heads"].values()]
        deviations = [h["max_rel_dev_from_form"] for h in heads]
        moves = [max(h["max_rel_move_with_v_at_centre"]) for h in heads]
        rows.append([NAMES[rule], arch, seed, f"{max(deviations):.1e}", f"{np.median(deviations):.1e}",
                     f"{max(moves):.1e}"])
    show(["rule", "arch", "seed", "max deviation", "median", "max move at centre"], rows)


def _ablation_table():
    """The network's κ at the final checkpoint with the previous-token head, layer 2, or one layer-2 head
    removed (values set to zero)."""
    print("\nAblations at the final checkpoint (values set to zero): the network's κ at the rule's lag.")
    rows = []
    for rule in ("stable", "noisy", "drift"):
        for seed, steps in _formed(rule, "attn"):
            r = _measurement(rule, "attn", seed, steps)
            prev_scores = settings.load("exp1/previous_token", rule, "attn", seed, steps)["prev_token"]
            prev_head = int(np.argmax(prev_scores))
            ablation = r["ablation"]
            lag_next = measure.LAG[rule][0]
            one_head = [ablation[f"L1h{h}"][str(lag_next)]["k"] for h in range(4)]
            rows.append([NAMES[rule], seed, f"{_kappa_value(r, 'net', lag_next):.2f}",
                         f"L0h{prev_head} ({prev_scores[prev_head]:.2f})",
                         f"{ablation[f'L0h{prev_head}'][str(lag_next)]['k']:.2f}",
                         f"{ablation['L1all'][str(lag_next)]['k']:.2f}", seed_range(one_head)])
    show(["rule", "seed", "κ net", "previous-token head", "without it", "without layer 2",
          "without one L2 head"],
         rows)


def _previous_token_lines():
    """The highest previous-token score among each network's first-layer heads, per rule and architecture."""
    print("\nPrevious-token scores of the first-layer heads at the final checkpoint (the "
          "highest per network):")
    for rule in RULES:
        for arch in ARCHS:
            scores = [max(settings.load("exp1/previous_token", rule, arch, seed, steps)["prev_token"])
                      for seed, steps in _group(rule, arch)]
            if scores:
                print(f"  {NAMES[rule]:12s} {arch:4s} {seed_range(scores)}")


def _by_age_lines_full():
    """The IH's attention by age among six earlier continuations, seed mean, against the optimal
    coefficients."""
    print("\nThe IH's attention by age among six earlier continuations (newest first), seed mean, against "
          "the")
    print("optimal linear coefficients:")
    for rule in RULES:
        for arch in ARCHS:
            rs = [_measurement(rule, arch, seed, steps) for seed, steps in _formed(rule, arch)]
            profiles = [profile for profile in (_profile(r, r["ih"]) for r in rs) if profile]
            if profiles:
                optimal = _profile(rs[0], rs[0]["ih"], which="opt")
                print(f"  {NAMES[rule]:12s} {arch:4s} head {np.round(np.mean(profiles, 0), 2).tolist()}  "
                      f"optimal {None if optimal is None else np.round(optimal, 2).tolist()}")


def _spacing_lines():
    """The gain's clock: the IH's attention by age on drifting sequences with 2, 6 and 12 active triggers."""
    print("\nThe gain's clock: the IH's attention by age among four earlier continuations "
          "on drifting sequences")
    print("with 2, 6 and 12 active triggers (mean spacing in tokens), against the optimal coefficients.")
    for rule in ("drift", "driftvar"):
        for seed in (0, 1):
            spacing = settings.load("exp1/spacing", rule, "attn", seed, STEPS)
            ih = _measurement(rule, "attn", seed, STEPS)["ih"]
            for n_active in ("2", "6", "12"):
                entry = spacing[n_active]
                layer_mean = np.mean([entry["heads"][h] for h in entry["heads"]], 0)
                print(f"  {NAMES[rule]:26s} seed {seed}, {n_active:>2s} triggers "
                      f"({entry['mean_gap_tokens']:4.1f} tokens): IH "
                      f"{np.round(entry['heads'][str(ih)], 2).tolist()}  layer 2 mean "
                      f"{np.round(layer_mean, 2).tolist()}  optimal "
                      f"{np.round(entry['opt'], 2).tolist()}")


def _copying_hurts_table():
    """Under alternation and no repeat: the largest induction score at any checkpoint, the final loss, and
    κ of the network and of the IH's held value."""
    print("\nWhere copying hurts: the largest induction score at any checkpoint, the final loss "
          "and κ of the network.")
    rows = []
    for rule, arch, seed, steps in runs():
        if rule in ("alternate", "antirep3"):
            rs = [_measurement(rule, arch, seed, step) for step in train.checkpoints(steps)]
            lag_next = measure.LAG[rule][0]
            final = rs[-1]
            rows.append([NAMES[rule], arch, seed, steps,
                         f"{max(_score(r) for r in rs):.2f}",
                         f"{final['nll_net']:.2f} [{final['nll_opt']:.2f}]",
                         f"{_kappa_value(final, 'net', lag_next):.2f}", f"{_centre_kappa(final):.2f}",
                         f"{_kappa_value(final, 'centre_h' + str(final['ih']), measure.LAG[rule][1]):.2f}"])
    show(["rule", "arch", "seed", "steps", "max IH score", "loss [opt]", "κ net", "κ_E IH centre",
          "κ IH dec held"], rows)


def _baseline_lines():
    """The test loss of simple predictors of a trigger's continuation, per rule."""
    print("Losses of simple predictors (uniform; an average of the earlier continuations; the "
          "newest; the optimum):")
    for rule in RULES:
        losses = settings.load("exp1/baselines", rule)
        print(f"  {NAMES[rule]:12s} " + "  ".join(f"{k} {v:.2f}" for k, v in losses.items()))


# ------------------------------------------------------------------ Figure 4

def figure_frame(path):
    """Figure 4, top: the frame from step 0, knowing at the phase change (small networks and Pythia); κ of the
    IH's centre through its value map, and of its held value decoded from attention (thin)."""
    from . import figures
    from .pretrained import pythia

    panels = []
    for rule, title in (("stable", "Small networks, fixed"), ("noisy", "Small networks, noisy"),
                        ("drift", "Small networks, drifting")):
        lines = []
        for seed, steps in _figure_group(rule, "attn"):
            lemma = settings.load("exp1/lemma", rule, "attn", seed, steps)
            rows = []
            for step in train.checkpoints(steps):
                m = _measurement(rule, "attn", seed, step)
                ih, lag_held = m["ih"], measure.LAG[rule][1]
                heads = lemma["per_step"][str(step)]["heads"]
                rows.append(dict(step=max(step, 1),
                                 dev=max(h["max_rel_dev_from_form"] for h in heads.values()),
                                 a=heads[str(ih)]["a_median"][measure.MU_ZERO], ind=_score(m),
                                 kc=_centre_kappa(m), kd=_kappa_value(m, f"centre_h{ih}", lag_held),
                                 ko=_kappa_value(m, "opt_centre", lag_held)))
            lines.append(rows)
        panels.append((title, lines))
    for size in pythia.SIZES:
        rows = pythia.frame_rows(size)
        if rows:
            panels.append((f"Pythia-{size}, noisy", [rows]))
    figures.frame_over_training(panels, path, ylim_dev=(1e-8, 1e0))


def figure_weights(path):
    """Figure 4, bottom: the induction head's attention by age against the optimal linear coefficients."""
    from . import figures

    data = []
    for rule in RULES:
        curves = {}
        for arch in ARCHS:
            rs = [_measurement(rule, arch, seed, steps) for seed, steps in _figure_group(rule, arch)]
            profiles = [profile for profile in (_profile(r, r["ih"]) for r in rs) if profile]
            if profiles:
                curves[arch] = np.mean(profiles, 0)
        rs = [_measurement(rule, "attn", seed, steps) for seed, steps in _figure_group(rule, "attn")]
        optimal = _profile(rs[0], rs[0]["ih"], which="opt") if rs else None
        data.append((NAMES[rule], curves, optimal))
    figures.attention_by_age(data, path)


# ------------------------------------------------------------------ Pythia and Qwen

def run_pretrained():
    """Pythia and Qwen (with settings.PRETRAINED; otherwise the cached results are reported as they are)."""
    from .pretrained import pythia, qwen

    if settings.PRETRAINED:
        pythia.run()
        qwen.run()


def report_pretrained():
    """The tables behind §6.1's paragraphs on Pythia and Qwen."""
    from .pretrained import pythia, qwen

    pythia.report()
    print()
    qwen.report()


# ------------------------------------------------------------------ the notebook's summaries
# One line per claim of §6.1, from the same cached results as report() and report_pretrained().

PLATEAU_STEPS = (100, 200, 300)  # the plateau before the phase change (§6.1)
FORMED_SCORE_SMALL = 0.5  # a small network's IH has formed once its induction score exceeds this


def summary():
    """Print the notebook's summary of §6.1 for the small networks."""
    lines = [_lemma_line(), _untrained_line(), _plateau_line(), _phase_change_lines(),
             [_final_tracking_line(rule) for rule in FORMING_RULES], _ablation_line(), _by_age_lines()]
    if not settings.FAST:
        lines += [_token_clock_lines(), _copying_hurts_lines()]
    reports.print_summary("Experiment 1, small attention-only networks: a–b is the range over seeds; "
                          "[the optimum]", lines)


def _forming_runs():
    """The attention-only runs of the rules under which a head forms: (rule, seed, steps)."""
    return [(rule, seed, steps) for rule in FORMING_RULES for seed, steps in _group(rule, "attn")]


def _lemma_line():
    """The largest deviation from the mixing lemma's form per run, over every checkpoint and second-layer
    head (claim: the form holds to rounding at every checkpoint)."""
    largest = []
    for rule, arch, seed, steps in runs():
        lemma = settings.load("exp1/lemma", rule, arch, seed, steps)
        largest.append(max(h["max_rel_dev_from_form"] for at_step in lemma["per_step"].values()
                           for h in at_step["heads"].values()))
    return (f"Mixing lemma's form holds at every checkpoint and second-layer head: deviation "
            f"{reports.tiny_span(largest)}")


def _untrained_line():
    """At step 0: the IH's gain and κ of its centre, and of its decoded held value (claim: untrained,
    attention is diffuse and the centre barely tracks)."""
    first = [(rule, _measurement(rule, "attn", seed, 0)) for rule, seed, steps in _forming_runs()]
    return (f"Untrained: attention diffuse, gain a_τ {reports.span([_gain(r) for rule, r in first], 3)}; "
            f"centre κ {reports.span([_centre_kappa(r) for rule, r in first])} (decoded held value "
            f"{reports.span([_held_kappa(r, rule) for rule, r in first])})")


def _plateau_line():
    """The IH's lowest gain per run between steps 100 and 300, against step 0 (claim: through the
    plateau, attention on the continuations falls further)."""
    lowest = [min(_gain(_measurement(rule, "attn", seed, step)) for step in PLATEAU_STEPS
                  if step in train.checkpoints(steps))
              for rule, seed, steps in _forming_runs()]
    first = [_gain(_measurement(rule, "attn", seed, 0)) for rule, seed, steps in _forming_runs()]
    return (f"Plateau (steps 100–300): the lowest gain a_τ per run {reports.span(lowest, 3)} "
            f"[untrained {reports.span(first, 3)}]")


def _phase_change(rule, seed, steps):
    """The IH's measurements at the checkpoints just before and at the first one where its induction
    score exceeds FORMED_SCORE_SMALL, and the steps between them; None if it never does."""
    checkpoints = train.checkpoints(steps)
    rs = [_measurement(rule, "attn", seed, step) for step in checkpoints]
    k = next((i for i, r in enumerate(rs) if _score(r) > FORMED_SCORE_SMALL), None)
    return None if not k else (rs[k - 1], rs[k], checkpoints[k] - checkpoints[k - 1])


def _phase_change_lines():
    """The induction score and κ of the centre (and of the decoded held value) across the phase change
    (claim: the heads form abruptly, and in the same interval the centre comes to track)."""
    changes = [(rule, _phase_change(rule, seed, steps)) for rule, seed, steps in _forming_runs()]
    changes = [(rule, change) for rule, change in changes if change]
    if not changes:
        return "No induction head formed (induction score above 0.5) in these runs"
    before = [change[0] for rule, change in changes]
    after = [change[1] for rule, change in changes]
    gaps = [change[2] for rule, change in changes]
    lines = [f"Heads form abruptly: within one checkpoint interval ({min(gaps):,}–{max(gaps):,} steps) the "
             f"induction score",
             f"  goes {reports.span([_score(r) for r in before])} → "
             f"{reports.span([_score(r) for r in after])}, "
             "the centre's κ "
             f"{reports.span([_centre_kappa(change[0]) for rule, change in changes])} → "
             f"{reports.span([_centre_kappa(change[1]) for rule, change in changes])}",
             "  (decoded held value "
             f"{reports.span([_held_kappa(change[0], rule) for rule, change in changes])} → "
             f"{reports.span([_held_kappa(change[1], rule) for rule, change in changes])})"]
    for rule, seed in sorted(NOT_FORMED):
        largest = max(_score(_measurement(rule, "attn", seed, step)) for step in train.checkpoints(STEPS))
        lines.append(f"  ({len(changes)} of {len(_forming_runs())} runs; in {NAMES[rule]} seed {seed} no "
                     f"head formed within {STEPS:,} steps, largest induction score {largest:.2f}: left out "
                     "below)")
    return lines


def _final_tracking_line(rule):
    """At the final checkpoint: κ of the IH's centre (against the optimal held value's), of its decoded held
    value, and of the network (against the optimum's) (claim: the centre tracks the continuation about as
    well as the optimal predictor's held value)."""
    rs = [_measurement(rule, "attn", seed, steps) for seed, steps in _formed(rule, "attn")]
    lag_next, lag_held = measure.LAG[rule]
    return (f"Centre tracks, {NAMES[rule]} rule: κ {reports.span([_centre_kappa(r) for r in rs])} "
            f"[{reports.span([_kappa_value(r, 'opt_centre', lag_held) for r in rs])}] (decoded held value "
            f"{reports.span([_held_kappa(r, rule) for r in rs])}); network "
            f"{reports.span([_kappa_value(r, 'net', lag_next) for r in rs])} "
            f"[{reports.span([_kappa_value(r, 'opt', lag_next) for r in rs])}]")


def _ablation_line():
    """The network's κ at the final checkpoint without its previous-token head and without layer 2
    (claim: removing either removes the network's tracking)."""
    full, without_head, without_layer = [], [], []
    for rule in FORMING_RULES:
        lag_next = str(measure.LAG[rule][0])
        for seed, steps in _formed(rule, "attn"):
            r = _measurement(rule, "attn", seed, steps)
            previous_token = int(np.argmax(settings.load("exp1/previous_token", rule, "attn", seed, steps)
                                           ["prev_token"]))
            full.append(_kappa_value(r, "net", measure.LAG[rule][0]))
            without_head.append(r["ablation"][f"L0h{previous_token}"][lag_next]["k"])
            without_layer.append(r["ablation"]["L1all"][lag_next]["k"])
    return (f"Ablation: network κ {reports.span(full)}, without the previous-token head "
            f"{reports.span(without_head)}, without layer 2 {reports.span(without_layer)}")


def _mean_profile(rule):
    """The IH's attention by age among six earlier continuations, newest first, mean over seeds; and the
    optimal linear coefficients (None where they were not measured)."""
    rs = [_measurement(rule, "attn", seed, steps) for seed, steps in _formed(rule, "attn")]
    profiles = [profile for profile in (_profile(r, r["ih"]) for r in rs) if profile]
    optimal = _profile(rs[0], rs[0]["ih"], which="opt")
    return (np.mean(profiles, 0) if profiles else None), optimal


def _by_age_lines():
    """The IH's attention by age against the optimal coefficients, and the correlation of the two (claim:
    attention by age follows the rule: equal where noisy, by recency where drifting, any where fixed)."""
    def numbers(profile):
        """The coefficients as text, or '–'."""
        return "–" if profile is None else " ".join(reports.number(x) for x in profile)

    lines = ["Attention by age (six earlier continuations, newest first; seed mean) [optimal coefficients]:"]
    for rule in ("noisy", "drift"):
        head, optimal = _mean_profile(rule)
        measurements = [_measurement(rule, "attn", seed, steps) for seed, steps in _formed(rule, "attn")]
        correlations = [_shape_r(m, m["ih"]) for m in measurements]
        lines.append(f"  {NAMES[rule]}: {numbers(head)} [{numbers(optimal)}]; correlation "
                     f"{reports.span(correlations)}")
    head, _ = _mean_profile("stable")
    gains = [_gain(_measurement("stable", "attn", seed, steps)) for seed, steps in _formed("stable", "attn")]
    lines.append(f"  fixed (any coefficients optimal) leans to older: {numbers(head)}; "
                 f"gain a_τ {reports.span(gains)}")
    return lines


def _token_clock_lines():
    """The IH's attention on the newest of four earlier continuations when triggers recur more or less
    often than in training (claim: the gain is scheduled in token time)."""
    spacing = {name: settings.load("exp1/spacing", "drift", "attn", seed, STEPS)
               for name, seed in (("s0", 0), ("s1", 1))}
    heads = {name: str(_measurement("drift", "attn", int(name[1]), STEPS)["ih"]) for name in spacing}
    triggers = ("2", "6", "12")
    gaps = " / ".join(f"{spacing['s0'][t]['mean_gap_tokens']:.1f}" for t in triggers)
    newest = " / ".join(reports.span([spacing[name][t]["heads"][heads[name]][0] for name in spacing])
                        for t in triggers)
    optimal = reports.span([spacing[name][t]["opt"][0] for name in spacing for t in triggers])
    return [f"Gain scheduled in tokens (drifting): on the newest, triggers {gaps} tokens apart:",
            f"  {newest} [optimal {optimal}]"]


def _copying_hurts_lines():
    """The largest induction score at any checkpoint, and the network's and the centre's κ at the end (and the
    decoded held value's), under alternation and no repeat (claim: where copying hurts, no induction head
    forms)."""
    largest, network, held, centre = {}, {}, {}, {}
    for rule, arch, seed, steps in runs():
        if rule not in ("alternate", "antirep3"):
            continue
        rs = [_measurement(rule, arch, seed, step) for step in train.checkpoints(steps)]
        largest.setdefault(rule, []).append(max(_score(r) for r in rs))
        network.setdefault(rule, []).append((_kappa_value(rs[-1], "net", measure.LAG[rule][0]),
                                             _kappa_value(rs[-1], "opt", measure.LAG[rule][0])))
        held.setdefault(rule, []).append(_held_kappa(rs[-1], rule))
        centre.setdefault(rule, []).append(_centre_kappa(rs[-1]))
    longest = max(steps for rule, arch, seed, steps in runs())

    def kappa(rule):
        """The network's κ under one rule, [the optimum's]."""
        return (f"{NAMES[rule]} {reports.span([k for k, o in network[rule]])} "
                f"[{reports.span([o for k, o in network[rule]])}]")

    return [f"When copying hurts no induction head forms: largest induction score "
            f"{reports.span(largest['alternate'] + largest['antirep3'])} at any checkpoint",
            f"  (up to {longest:,} steps); network κ {kappa('alternate')}, {kappa('antirep3')}",
            f"  no repeat: the centre moves against the change, κ {reports.span(centre['antirep3'])} "
            f"(the convex limit; decoded held value {reports.span(held['antirep3'])})"]


PYTHIA_LAGS = dict(stable="map0", noisy="map0", drift="1")  # as in pythia.report
QWEN_LAGS = dict(stable="map0", noisy="map0", drift="1", antirep3="1", alternate="map0")  # as in qwen.report
FORMED_SCORE = 0.7  # Pythia's head counts as formed where its induction score (noisy rule) is at least this
RECENT_HEAD_MIN = 0.4  # a Qwen head 'weighs recent occurrences' with at least this attention on the newest


def summary_pretrained():
    """Print the notebook's summary of §6.1's paragraphs on Pythia and Qwen."""
    from .pretrained import pythia, qwen

    lines = []
    if all(pythia.available(size) for size in pythia.SIZES):
        lines += [_pythia_lemma_line(), _pythia_formation_lines(), _pythia_tracking_lines()]
    else:
        lines.append("Pythia: no cached results (set TRACKING_PRETRAINED=1 to compute them)")
    if all(settings.cached("pretrained/qwen_induction", c) for c in qwen.RULES + qwen.SPACINGS) and all(
            settings.cached("pretrained/qwen_valuespace", c) for c in qwen.RULES):
        lines += [_qwen_bank_lines(), _qwen_tracking_lines(), _qwen_clock_line(), _qwen_lemma_line()]
    else:
        lines.append("Qwen2.5-0.5B: no cached results (set TRACKING_PRETRAINED=1 to compute them)")
    reports.print_summary("Experiment 1, pretrained: Pythia-70m and -160m over pretraining; Qwen2.5-0.5B; "
                          "[the optimum]", lines)


def _pythia_checkpoints(size):
    """Pythia's cached checkpoints in order: (step, its tap check, its measurement)."""
    from .pretrained import pythia

    rows = [(int(rev[4:]), settings.load("pretrained/pythia_tapcheck", size, rev),
             settings.load("pretrained/pythia", size, rev)) for rev in pythia.available(size)]
    return sorted(rows, key=lambda row: row[0])


def _pythia_formed(measurement):
    """Whether Pythia's induction head has formed: its induction score on the noisy rule is at least
    FORMED_SCORE."""
    return measurement["conds"]["noisy"]["ih_score"] >= FORMED_SCORE


def _pythia_lemma_line():
    """The induction head's largest deviation from the lemma's form, and the tap's logit error, over every
    checkpoint (claim: it keeps the lemma's form at every checkpoint)."""
    from .pretrained import pythia

    checks = [tapcheck for size in pythia.SIZES for step, tapcheck, d in _pythia_checkpoints(size)]
    return (f"Pythia: the lemma's form at every checkpoint, deviation ≤ "
            f"{reports.tiny(max(t['max_rel_dev_from_form'] for t in checks))}; tap's logit error "
            f"{reports.tiny(max(t['logits_max_abs_diff'] for t in checks))}")


def _pythia_formation_lines():
    """The checkpoints between which each model's induction head forms, and its gain on the newest there
    (claim: the heads form between 512 and 1,000 steps, and the gain rises several-fold)."""
    from .pretrained import pythia

    parts = []
    for size in pythia.SIZES:
        rows = _pythia_checkpoints(size)
        k = next((i for i, (step, tapcheck, d) in enumerate(rows) if _pythia_formed(d)), None)
        if not k:
            parts.append(f"{size}: no phase change between cached checkpoints")
            continue
        (step0, check0, _), (step1, check1, _) = rows[k - 1], rows[k]
        parts.append(f"{size} steps {step0:,} → {step1:,}, a_τ {pythia.gain_at_rest(check0):.3f} → "
                     f"{pythia.gain_at_rest(check1):.3f}")
    return ["Pythia's induction heads form between two checkpoints, and their gain a_τ on the newest rises:",
            "  " + "; ".join(parts)]


def _pythia_tracking_lines():
    """κ of the induction head's centre through its value map once it has formed, per rule, against the
    optimal held value's, and of its decoded held value (claim: nearly full where fixed, most of the way
    where noisy, more than half the optimum's where drifting)."""
    from .induction.knowing import COVERAGE_MIN
    from .pretrained import pythia

    held, optimal, weakened = {c: [] for c in PYTHIA_LAGS}, {c: [] for c in PYTHIA_LAGS}, []
    centre, centre_t, coverage = {c: [] for c in PYTHIA_LAGS}, {c: [] for c in PYTHIA_LAGS}, []
    for size in pythia.SIZES:
        rows = _pythia_checkpoints(size)
        first = next((i for i, (step, tapcheck, d) in enumerate(rows) if _pythia_formed(d)), len(rows))
        for step, tapcheck, d in rows[first:]:
            if not _pythia_formed(d):
                weakened.append((size, step, d))
                continue
            for rule, lag in PYTHIA_LAGS.items():
                kappa = d["conds"][rule]["kappa"]
                held[rule].append(((kappa.get("centre") or {}).get(lag) or {}).get("k"))
                optimal[rule].append(((kappa.get("opt_centre") or {}).get(lag) or {}).get("k"))
                centre[rule].append(pythia.centre_kappa(size, f"step{step}", rule))
                centre_t[rule].append(pythia.centre_kappa(size, f"step{step}", rule, form="T"))
                coverage.append((size, step, pythia.centre_kappa(size, f"step{step}", rule, "cov")))
    names = dict(stable="fixed", noisy="noisy", drift="drifting")
    lines = ["  κ of the IH's centre: " + ", ".join(
        f"{names[rule]} {reports.span(centre[rule])} [{reports.span(optimal[rule])}]" for rule in PYTHIA_LAGS)
             + f" (coverage {reports.span([c for size, step, c in coverage])}"
             + (", below the 0.1 at which the frame applies along the cause at " + ", ".join(
                 sorted({f"{size} {step:,}" for size, step, c in coverage if c < COVERAGE_MIN},
                        key=lambda x: (x.split()[0], int(x.split()[1].replace(",", "")))))
                + f": {reports.span([c for size, step, c in coverage if c < COVERAGE_MIN])}"
                if any(c < COVERAGE_MIN for size, step, c in coverage) else "") + ")",
             "  (decoded held value: " + ", ".join(f"{names[rule]} {reports.span(held[rule])}"
                                                   for rule in PYTHIA_LAGS) + ";",
             "   input's response from the word swapped in the unchanged sequence: "
             + ", ".join(f"{names[rule]} {reports.span(centre_t[rule])}" for rule in PYTHIA_LAGS) + ")"]
    if weakened:
        steps = " and ".join(f"{step:,}" for size, step, d in weakened)
        scores = [d["conds"][rule]["ih_score"] for size, step, d in weakened for rule in PYTHIA_LAGS]
        sizes = ", ".join(sorted({size for size, step, d in weakened}))
        lines.append(f"  (left out: {sizes} at {steps} steps, when its head weakens: induction score "
                     f"{reports.span(scores)})")
    return lines


def _qwen_profile(d, name):
    """A Qwen head's attention by age among four earlier continuations, newest first."""
    return next(r["head"] for r in d["heads"][name]["profiles"] if r["n"] == 4)


def _qwen_bank_lines():
    """The induction heads' attention on the newest continuation across heads and its largest change across
    the rules (claim: each head weighs a trigger's history in its own fixed way, a bank of windows)."""
    from .pretrained import qwen

    by_rule = {rule: settings.load("pretrained/qwen_induction", rule) for rule in qwen.RULES}
    names = by_rule["stable"]["IH"]
    newest = {name: [_qwen_profile(by_rule[rule], name)[0] for rule in qwen.RULES] for name in names}
    change = max(max(v) - min(v) for v in newest.values())
    return [f"Qwen2.5-0.5B: {len(names)} induction heads, a bank of fixed windows: attention on the newest",
            f"  {reports.span([x for v in newest.values() for x in v])} across heads, changing by at most "
            f"{change:.2f} across the five rules"]


def _qwen_tracking_lines():
    """κ of each induction head's centre through its value map (pretrained/valuespace.py's κ_E2) under the
    fixed, drifting and no-repeat rules, against the optimal held value's, split by whether the frame applies
    along the cause (coverage ≥ knowing.COVERAGE_MIN); and κ of the decoded held value (claim: most of the
    way where fixed; as far as the optimum in the heads weighing recent occurrences where drifting; against
    the change where nothing repeats)."""
    from .induction.knowing import COVERAGE_MIN

    def kappas(rule):
        """The rule's measurement, per head κ of its centre and its coverage, κ of its decoded held value, and
        the optimal held value's κ."""
        d = settings.load("pretrained/qwen_induction", rule)
        kappa = d["kappa"]
        held = {name: ((kappa.get(f"centre_{name}") or {}).get(QWEN_LAGS[rule]) or {}).get("k")
                for name in d["IH"]}
        value_space = settings.load("pretrained/qwen_valuespace", rule)["heads"]
        centre = {name: value_space[name]["E2"]["k"] for name in d["IH"]}
        coverage = {name: value_space[name]["E2"]["cov"] for name in d["IH"]}
        optimal = ((kappa.get("opt_centre") or {}).get(QWEN_LAGS[rule]) or {}).get("k")
        return d, centre, coverage, held, optimal

    def split(names, centre, coverage, optimal=None):
        """κ of the centres where the frame applies along the cause [the optimum's], and of the others with
        their coverage."""
        on = [n for n in names if coverage[n] >= COVERAGE_MIN]
        off = [n for n in names if coverage[n] < COVERAGE_MIN]
        text = (f"κ {reports.span([centre[n] for n in on])}"
                + ("" if optimal is None else f" [{reports.number(optimal)}]") + f" ({len(on)} heads)")
        if off:
            text += (f"; frame off the cause in {len(off)} (coverage {reports.span([coverage[n] for n in off])},"
                     f" κ {reports.span([centre[n] for n in off])})")
        return text

    lines = []
    d, centre, coverage, held, optimal = kappas("stable")
    lines.append(f"Qwen, fixed rule: the heads' centres {split(d['IH'], centre, coverage, optimal)} (decoded "
                 f"held value {reports.span(held.values())})")
    d, centre, coverage, held, optimal = kappas("drift")
    recent = [name for name in d["IH"] if _qwen_profile(d, name)[0] > RECENT_HEAD_MIN]
    others = [name for name in d["IH"] if name not in recent]
    lines.append(f"Qwen, drifting: heads above 0.4 on the newest ({', '.join(recent)}) "
                 + ", ".join(f"{n} κ {reports.number(centre[n])} (coverage {reports.number(coverage[n])})"
                             for n in recent)
                 + f" [{reports.number(optimal)}]; others {split(others, centre, coverage)} (decoded held value "
                 f"{reports.span([held[name] for name in recent])}; others "
                 f"{reports.span([held[name] for name in others])})")
    d, centre, coverage, held, optimal = kappas("antirep3")
    lines.append(f"Qwen, no repeat: the heads' centres κ {reports.span(centre.values())} "
                 f"[{reports.number(optimal)}] (decoded held value {reports.span(held.values())})")
    return lines


def _qwen_clock_line():
    """The largest change of a copying head's attention by age between drifting sequences with 2 and with 12
    active triggers (claim: the gain runs mostly in occurrence time)."""
    sparse = settings.load("pretrained/qwen_induction", "space2")
    dense = settings.load("pretrained/qwen_induction", "space12")
    change = max(abs(a - b) for name in sparse["copying"]
                 for a, b in zip(_qwen_profile(sparse, name), _qwen_profile(dense, name)))
    return ["Qwen's gain runs mostly in occurrence time: from 2 to 12 active triggers a copying head's",
            f"  attention by age moves at most {change:.2f}"]


def _qwen_lemma_line():
    """The copying heads' largest deviation from the lemma's form over the rules (claim: Qwen's induction
    heads have the lemma's form)."""
    from .pretrained import qwen

    deviations = [h["max_rel_dev_from_form"] for rule in qwen.RULES
                  for h in settings.load("pretrained/qwen_induction", rule)["lemma"].values()]
    return f"Qwen's copying heads keep the lemma's form: deviation ≤ {reports.tiny(max(deviations))}"
