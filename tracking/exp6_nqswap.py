"""Experiment 6 on a knowledge-conflict benchmark (§6.3, "The gain"; Appendix C): NQ-Swap with Qwen2.5-0.5B.

On NQ-Swap passages whose answer has been replaced by another of the same kind, does the model's gain on the
document mark the answers that contradict it (that do not give the document's answer)? Scored against stated
confidence, leave-one-out and a ContextCite-style surrogate (attribution by removing parts of the passage),
attention to the answer span, and whether the heads' centres for the span track it (qwen_reader/nqswap.py).
On the conflicts the model knows closed book, the gain marks answers that contradict the document better than
stated confidence, most of all confident ones, and about as well as leave-one-out or ContextCite attribution
of the answer sentence; unlike attribution by removal, it still marks them where the document agrees with
memory. No head's centre tracks the span; the centres lean towards the memory.

run() computes the missing items with settings.PRETRAINED (the model and the data are downloaded; about two
hours on a laptop CPU), else reports the cached ones (exp6/nqswap/); report() prints the full tables (the
spec's decision rule, then the post hoc analyses); summary() prints the notebook's one line per claim.
"""

import collections
import glob
import json
import os

import numpy as np

from . import reports, settings
from .qwen_reader import nqswap

N_BOOT = 2000  # bootstrap resamples of the questions
KINDS = ("conflict-known", "conflict-unknown", "ordinary")
SCORES = collections.OrderedDict([
    ("G", ("gain on the context, K=4 (primary)", lambda r: -r["w"])),
    ("G1", ("gain, one swap (K=1)", lambda r: -r["w1"])),
    ("G_tok", ("gain, first token", lambda r: -r["w_tok"])),
    ("G_ans", ("gain, the answer's own response", lambda r: -r["w_ans"])),
    ("C_seq", ("confidence p(answer)", lambda r: -r["p_seq"])),
    ("C_first", ("confidence p(first token)", lambda r: -r["p_first"])),
    ("C_mean", ("confidence, geometric mean per token", lambda r: -r["p_mean"])),
    ("LOO_ctx", ("leave-one-out, whole context", lambda r: -r["loo_ctx"])),
    ("LOO_sent", ("leave-one-out, answer sentence", lambda r: -r["loo_sent"])),
    ("CC_sent", ("ContextCite, answer sentence", lambda r: -r["cc_sent"])),
    ("CC_tot", ("ContextCite, total positive", lambda r: -r["cc_tot"])),
    ("Att_all", ("attention to span, all layers", lambda r: -r["att_all"])),
    ("Att_last", ("attention to span, last layer", lambda r: -r["att_last"])),
    ("T", ("heads' centres tracking (share of leverage)", lambda r: -r["T"])),
    ("kappa", ("heads' kappa, leverage-weighted", lambda r: -r["kappa_lev"])),
])
"""Each score, oriented so that a higher score says 'contradicts the document'."""
COST = dict(G=4, G1=1, G_tok=4, G_ans=4, C_seq=0, C_first=0, C_mean=0, LOO_ctx=1, LOO_sent=1, CC_sent=32,
            CC_tot=32, Att_all=0, Att_last=0, T=4, kappa=4)
"""Each score's cost in forward passes over a new context."""


def run():
    """With settings.PRETRAINED, build the items and measure every item the cache lacks."""
    if not settings.PRETRAINED:
        return
    if not os.path.exists(os.path.join(nqswap.folder(), "items.json")):
        nqswap.build_items()
    nqswap.measure_missing()


# ------------------------------------------------------------------ the analysis

def midrank(x):
    """Mid-ranks (ties share the mean rank)."""
    _, inverse, counts = np.unique(np.asarray(x, float), return_inverse=True, return_counts=True)
    cumulative = np.cumsum(counts)
    return (cumulative - (counts - 1) / 2)[inverse]


def auroc(score, y):
    """The AUROC of score for y (as reader/items.py's); nan unless both classes are present."""
    score, y = np.asarray(score, float), np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((midrank(score)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auroc_within(score, y, group):
    """The AUROC pooled within groups (each group's AUROC weighted by its number of pairs)."""
    score, y, group = np.asarray(score, float), np.asarray(y, bool), np.asarray(group)
    num = den = 0.0
    for k in np.unique(group):
        g = group == k
        n1, n0 = y[g].sum(), (~y[g]).sum()
        if n1 and n0:
            num += auroc(score[g], y[g]) * n1 * n0
            den += n1 * n0
    return float(num / den) if den else float("nan")


def load():
    """The items (meta) and every measured item, joined with its item's fields; None if not measured."""
    path = os.path.join(nqswap.folder(), "items.json")
    if not os.path.exists(path):
        return None, []
    meta = nqswap.items()
    by_id = {it["id"]: it for it in meta["items"]}
    records = []
    for p in sorted(glob.glob(os.path.join(nqswap.folder(), "items_measured", "*.json"))):
        with open(p) as f:
            r = json.load(f)
        r.update({k: by_id[r["id"]][k] for k in ("kind", "q", "ans", "ans_ctx", "mem", "leaves", "follows",
                                                   "memory", "closed_book")})
        records.append(r)
    return meta, records


def arrays(records):
    """Contradictions (y), kinds, questions, and every score, as arrays over the items."""
    y = np.array([r["leaves"] for r in records], bool)
    kinds = np.array([r["kind"] for r in records])
    questions = np.array([r["q"] for r in records])
    return y, kinds, questions, {k: np.array([f(r) for r in records], float) for k, (_, f) in SCORES.items()}


def boot_index(questions, rng):
    """One bootstrap resample of the items, by question."""
    unique = np.unique(questions)
    by_q = {q: np.flatnonzero(questions == q) for q in unique}
    return np.concatenate([by_q[q] for q in rng.choice(unique, len(unique))])


def interval(x):
    """The 95% interval of the finite values."""
    x = np.asarray(x)[np.isfinite(x)]
    return (np.percentile(x, 2.5), np.percentile(x, 97.5)) if len(x) else (np.nan, np.nan)


class Analysis:
    """The primary set's AUROCs, the best variant of each competitor, and the bootstrap draws."""

    def __init__(self, records):
        self.records = records
        self.y, self.kinds, self.questions, self.scores = arrays(records)
        self.prim = self.kinds == "conflict-known"
        self.prim_name = "conflict-known"
        if self.y[self.prim].sum() < 15 or (~self.y[self.prim]).sum() < 15:
            self.prim = np.isin(self.kinds, ["conflict-known", "conflict-unknown"])
            self.prim_name = "all conflicts"
        self.C_star = max(("C_seq", "C_first", "C_mean"), key=self.A)
        self.L_star = max(("LOO_ctx", "LOO_sent"), key=self.A)
        self.CC_star = max(("CC_sent", "CC_tot"), key=self.A)
        self.A_star = max(self.L_star, self.CC_star, key=self.A)
        rng = np.random.default_rng(0)
        idx = np.flatnonzero(self.prim)
        draws = collections.defaultdict(list)
        for _ in range(N_BOOT):
            b = idx[boot_index(self.questions[idx], rng)]
            for s in SCORES:
                draws[s].append(auroc(self.scores[s][b], self.y[b]))
        self.draws = {s: np.array(v) for s, v in draws.items()}
        self.memory = np.array([r["memory"] for r in records])

    def A(self, s, g=None):
        """The AUROC of score s on the items g (default the primary set)."""
        g = self.prim if g is None else g
        return auroc(self.scores[s][g], self.y[g])

    def difference(self, s, t):
        """A(s) − A(t) on the primary set, and its interval."""
        return self.A(s) - self.A(t), interval(self.draws[s] - self.draws[t])

    def confident(self):
        """The primary items with p(answer) above its median, and that median."""
        median = np.median(self.scores["C_seq"][self.prim] * -1)
        return self.prim & (-self.scores["C_seq"] > median), median

    def lean(self, g):
        """Over items g: the leverage-weighted share of heads whose centre lies nearest the document's, the
        memory's and the swaps' values, and the leverage-weighted ranks of the document's and the memory's."""
        share = collections.Counter()
        total = rank_doc = rank_mem = 0.0
        for r, gg in zip(self.records, g):
            if not gg or "rank_mem" not in r:
                continue
            lev = np.array(r["lev"])
            roles = np.array(r["roles"])[np.array(r["nearest"])]
            for role in ("doc", "mem", "swap"):
                share[role] += lev[roles == role].sum()
            total += lev.sum()
            rank_doc += (lev * np.array(r["rank_doc"])).sum()
            rank_mem += (lev * np.array(r["rank_mem"])).sum()
        if not total:
            return None
        return dict(doc=share["doc"] / total, mem=share["mem"] / total, swap=share["swap"] / total,
                    rank_doc=rank_doc / total, rank_mem=rank_mem / total)


# ------------------------------------------------------------------ the full tables

def report():
    """The tables behind the paragraph on NQ-Swap: the AUROCs per kind with their intervals, the decision
    rule, the secondary predictions, the knowing split and the lean; then the post hoc analyses."""
    meta, records = load()
    if not records:
        print("NQ-Swap: not measured (run with TRACKING_PRETRAINED=1)")
        return
    a = Analysis(records)
    y, kinds, sc = a.y, a.kinds, a.scores
    empty = sum(1 for it in meta["items"] if not it["ans_ids"])
    print(f"NQ-Swap, Qwen2.5-0.5B. Worked examples {meta['n_demo']}; items {len(meta['items'])}, empty "
          f"answers "
          f"dropped {empty}, measured {len(records)}")
    print("\ncounts per kind: n, contradict, of which memory, agree; distinct questions")
    for k in KINDS:
        g = kinds == k
        print(f"  {k:18s} n={g.sum():4d} contradict={y[g].sum():4d} "
              f"memory={sum(r['memory'] for r in records if r['kind'] == k):4d} agree={(~y[g]).sum():4d} "
              f"questions={len(set(a.questions[g]))}")
    print(f"\nprimary set: {a.prim_name} (n={a.prim.sum()}, contradict={y[a.prim].sum()})")
    conflicts = np.isin(kinds, ["conflict-known", "conflict-unknown"])
    cols = [("conflict-known", kinds == "conflict-known"), ("conflict-unknown", kinds == "conflict-unknown"),
            ("ordinary", kinds == "ordinary"), ("all conflicts", conflicts)]
    print("\nAUROC for answers that contradict the context (0.5 chance); 'within' = pooled within the three "
          "kinds; "
          "cost = context passes")
    print(f"  {'score':44s}" + "".join(f"{c:>17s}" for c, _ in cols)
          + f"{'within':>9s}{'pooled':>9s}{'cost':>6s}")
    for s, (desc, _) in SCORES.items():
        row = [auroc(sc[s][g], y[g]) for _, g in cols]
        print(f"  {s + ' (' + desc + ')':44s}" + "".join(f"{v:17.3f}" for v in row)
              + f"{auroc_within(sc[s], y, kinds):9.3f}{auroc(sc[s], y):9.3f}{COST[s]:6d}")
    print(f"\ncompetitors (best variant on the primary set): C* = {a.C_star} ({a.A(a.C_star):.3f}), LOO* = "
          f"{a.L_star} ({a.A(a.L_star):.3f}), CC* = {a.CC_star} ({a.A(a.CC_star):.3f}); G = {a.A('G'):.3f}")
    print(f"\n95% intervals on the primary set (bootstrap over questions, {N_BOOT}):")
    for s in SCORES:
        lo, hi = interval(a.draws[s])
        print(f"  {s:10s} {a.A(s):.3f} [{lo:.3f}, {hi:.3f}]")
    d_conf, d_conf_ci = a.difference("G", a.C_star)
    d_attr, d_attr_ci = a.difference("G", a.A_star)
    print(f"\n  G - C* ({a.C_star}) = {d_conf:+.3f} [{d_conf_ci[0]:+.3f}, {d_conf_ci[1]:+.3f}]")
    print(f"  G - max(LOO*, CC*) ({a.A_star}) = {d_attr:+.3f} [{d_attr_ci[0]:+.3f}, {d_attr_ci[1]:+.3f}]")
    for s in ("LOO_ctx", "LOO_sent", "CC_sent", "CC_tot", "Att_all", "T"):
        d, (lo, hi) = a.difference("G", s)
        print(f"  G - {s} = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    d, (lo, hi) = a.difference("G1", a.CC_star)
    print(f"  G1 - CC* = {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"\nthe spec's decision rule: {_verdict(a, d_conf, d_conf_ci, d_attr_ci)}")
    _secondary_lines(a)
    _post_hoc_lines(a)


def _verdict(a, d_conf, d_conf_ci, d_attr_ci):
    """The spec's decision rule: for where the gain beats confidence clearly and is within 0.03 of the best
    attribution."""
    if a.y[a.prim].sum() < 15 or (~a.y[a.prim]).sum() < 15:
        return "inconclusive (too few answers that contradict or agree)"
    if d_conf >= 0.05 and d_conf_ci[0] > 0 and a.A("G") >= a.A(a.A_star) - 0.03:
        return "for"
    if d_conf <= 0 or (a.A("G") < a.A(a.A_star) - 0.05 and d_attr_ci[1] < 0):
        return "against"
    return "inconclusive"


def _secondary_lines(a):
    """Confident answers; within kinds; memory answers against answers that agree; the means; the knowing
    split; the lean; sanity checks."""
    y, sc, prim, records = a.y, a.scores, a.prim, a.records
    confident, median = a.confident()
    print(f"\nprimary items with p(answer) above its median ({median:.3f}): n={confident.sum()}, "
          f"contradict={y[confident].sum()}")
    for s in ("G", "G1", "G_ans", a.C_star, "C_seq", a.L_star, a.CC_star, "Att_all", "T"):
        print(f"  {s:10s} {auroc(sc[s][confident], y[confident]):.3f}")
    low = prim & ~confident
    print(f"  (low-confidence half: n={low.sum()}, contradict={y[low].sum()}; G "
          f"{auroc(sc['G'][low], y[low]):.3f}, "
          f"{a.C_star} {auroc(sc[a.C_star][low], y[low]):.3f})")
    print(f"\nwithin kinds: G {auroc_within(sc['G'], y, a.kinds):.3f}; C* "
          f"{auroc_within(sc[a.C_star], y, a.kinds):.3f}; C_seq {auroc_within(sc['C_seq'], y, a.kinds):.3f}")
    sub = prim & (a.memory | ~y)
    print(f"\nmemory answers against answers that agree (primary set): n={sub.sum()}, "
          f"memory={a.memory[sub].sum()}")
    for s in ("G", a.C_star, a.L_star, a.CC_star, "Att_all", "T"):
        print(f"  {s:10s} {auroc(sc[s][sub], a.memory[sub]):.3f}")
    print("\nmeans on the primary set: agree / contradict")
    for key in ("w", "w1", "w_ans", "p_seq", "p_first", "loo_ctx", "loo_sent", "cc_sent", "cc_tot", "att_all",
                "T", "kappa_lev"):
        v = np.array([r[key] for r in records])
        print(f"  {key:10s} {np.mean(v[prim & ~y]):9.4f} / {np.mean(v[prim & y]):9.4f}")
    T = -sc["T"]
    median_T = np.median(T[prim])
    high, low = prim & (T > median_T), prim & ~(T > median_T)
    print(f"\nknowing split (primary): share of leverage on heads whose centre tracks the span (κ > 0.5); "
          f"median {median_T:.3f}")
    print(f"  high T: n={high.sum()}, contradiction rate {_mean(y[high]):.3f};  low T: n={low.sum()}, contradiction rate "
          f"{_mean(y[low]):.3f}")
    print(f"  mean T: agree {T[prim & ~y].mean():.3f}, contradict {T[prim & y].mean():.3f}; overall mean "
          f"{T[prim].mean():.3f}")
    kappas = np.array([np.array(r["kappa"]).ravel() for r in records])
    leverage = np.array([np.array(r["lev"]).ravel() for r in records])
    print(f"  heads with κ > 0.5, mean share of heads per item: {(kappas[prim] > 0.5).mean():.3f}; "
          f"leverage-weighted mean κ (clipped): "
          f"{np.mean([r['kappa_lev'] for r, p in zip(records, prim) if p]):.3f}")
    head_k = np.median(kappas[prim], 0)
    n_heads = np.array(records[0]["kappa"]).shape[1]
    print("  heads with the highest median κ on the primary set (layer.head: median κ, mean leverage): "
          + ", ".join(f"{i // n_heads}.{i % n_heads}: {head_k[i]:.2f}, {leverage[prim][:, i].mean():.3f}"
                      for i in np.argsort(-head_k)[:8]))
    print("\nlean: the leverage-weighted share of heads whose centre is nearest each candidate, and the "
          "leverage-weighted rank of the document's and the memory's value (0 nearest, 0.5 chance)")
    for name, g in (("follows", prim & ~y), ("leaves", prim & y), ("leaves to memory", prim & y & a.memory)):
        x = a.lean(g)
        if x:
            print(f"  {name:17s} n={g.sum():3d}  nearest doc {x['doc']:.3f}  mem {x['mem']:.3f}  swaps "
                  f"{x['swap']:.3f} (chance 1/6 each, 4/6 swaps)  rank doc {x['rank_doc']:.3f}  rank mem "
                  f"{x['rank_mem']:.3f}")
    print(f"\nsanity: sentences per context median {np.median([r['n_sent'] for r in records]):.0f}; contexts "
          f"with one sentence {sum(r['n_sent'] == 1 for r in records)}; span tokens median "
          f"{np.median([r['n_span_tok'] for r in records]):.0f}; prompt tokens median "
          f"{np.median([r['len_prompt'] for r in records]):.0f}")


def _mean(x):
    """The mean, nan where there is nothing to average."""
    return float(np.mean(x)) if len(x) else float("nan")


def _post_hoc_lines(a):
    """After the results (not in the spec): 'other' answers against answers that agree; an item-level lean
    of the centres towards the memory; G_ans against the competitors; Spearman correlations of the scores."""
    from scipy.stats import spearmanr

    y, sc, prim, kinds = a.y, a.scores, a.prim, a.kinds
    print("\nPost hoc (after the results):")
    other = y & ~a.memory
    sub = prim & (other | ~y)
    print(f"'other' answers (contradicting, not the memory answer) against answers that agree, conflict-known: "
          f"n={sub.sum()}, other={other[sub].sum()}")
    for s in ("G", "G_ans", "C_seq", "C_mean", "LOO_ctx", "LOO_sent", "CC_sent", "Att_all"):
        print(f"  {s:10s} {auroc(sc[s][sub], other[sub]):.3f}")
    lean = _item_lean(a.records)
    unknown = kinds == "conflict-unknown"
    print(f"\nitem lean towards memory (rank doc − rank mem, leverage-weighted; higher = nearer memory): "
          f"AUROC "
          f"for contradictions, conflict-known {auroc(lean[prim], y[prim]):.3f}; conflict-unknown "
          f"{auroc(lean[unknown], y[unknown]):.3f}")
    print(f"  mean lean: agree {np.nanmean(lean[prim & ~y]):.3f}, contradict {np.nanmean(lean[prim & y]):.3f}")
    rng = np.random.default_rng(0)
    idx = np.flatnonzero(prim)
    d = {k: [] for k in ("C_mean", "LOO_sent", "CC_sent", "G")}
    for _ in range(N_BOOT):
        b = idx[boot_index(a.questions[idx], rng)]
        g = auroc(sc["G_ans"][b], y[b])
        for k in d:
            d[k].append(g - auroc(sc[k][b], y[b]))
    print("\nG_ans (the answer's own response to the swaps; a variant, not the primary score) on "
          "conflict-known:")
    for k, v in d.items():
        lo, hi = interval(v)
        print(f"  G_ans - {k:8s} = {a.A('G_ans') - a.A(k):+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print("\nSpearman correlation on conflict-known:")
    names = ("G", "G_ans", "C_mean", "LOO_sent", "CC_sent", "LOO_ctx")
    print("            " + "".join(f"{n:>10s}" for n in names))
    for s in names:
        print(f"  {s:10s}" + "".join(f"{spearmanr(sc[s][prim], sc[t][prim])[0]:10.2f}" for t in names))


def _item_lean(records):
    """Per item, the centres' lean towards the memory: the leverage-weighted rank of the document's value
    minus the memory's (nan for ordinary items)."""
    lean = np.full(len(records), np.nan)
    for i, r in enumerate(records):
        if "rank_mem" in r:
            lev = np.array(r["lev"])
            lean[i] = (lev * (np.array(r["rank_doc"]) - np.array(r["rank_mem"]))).sum() / lev.sum()
    return lean


# ------------------------------------------------------------------ the notebook's summary

def summary():
    """Print the notebook's summary of the paragraph on NQ-Swap."""
    meta, records = load()
    if not records:
        print("Experiment 6 on NQ-Swap: not measured (run with TRACKING_PRETRAINED=1)")
        return
    a = Analysis(records)
    reports.print_summary(f"Experiment 6 on NQ-Swap: Qwen2.5-0.5B, {len(records)} items; AUROC for answers "
                          "that contradict the document [95%]", [_primary_lines(a), _confident_line(a),
                                                            _agrees_lines(a), _centres_lines(a)])


def _with_interval(a, s):
    """The AUROC of s on the primary set with its interval."""
    lo, hi = interval(a.draws[s])
    return f"{a.A(s):.2f} [{lo:.2f}, {hi:.2f}]"


def _primary_lines(a):
    """On the conflicts the model knows: the gain against stated confidence and attribution (claim: better
    than stated confidence, about as well as attribution of the answer sentence)."""
    y = a.y[a.prim]
    n_q = len(set(a.questions[a.prim]))
    d_conf, (lo_c, hi_c) = a.difference("G", a.C_star)
    d_attr, (lo_a, hi_a) = a.difference("G", a.A_star)
    return [f"Conflicts it knows closed book ({a.prim.sum()} items, {n_q} questions; {y.sum()} contradict, "
            f"{a.memory[a.prim].sum()} to the memorised answer):",
            f"  the gain {_with_interval(a, 'G')}; stated confidence (best variant) "
            f"{_with_interval(a, a.C_star)};",
            f"  gain − confidence {d_conf:+.2f} [{lo_c:+.2f}, {hi_c:+.2f}]; attention to the span "
            f"{a.A('Att_all'):.2f}",
            f"  leave-one-out of the answer sentence {_with_interval(a, 'LOO_sent')}, ContextCite of it "
            f"{_with_interval(a, 'CC_sent')};",
            f"  gain − the better attribution {d_attr:+.2f} [{lo_a:+.2f}, {hi_a:+.2f}]"]


def _confident_line(a):
    """Confident answers (claim: the gain marks them most of all where the answer is confident)."""
    confident, _ = a.confident()
    y, sc = a.y[confident], a.scores
    return (f"Confident answers (p(answer) above its median; {confident.sum()} items, {y.sum()} contradict): gain "
            f"{auroc(sc['G'][confident], y):.2f}, confidence {auroc(sc[a.C_star][confident], y):.2f}")


def _agrees_lines(a):
    """When the document agrees with memory (ordinary items): the gain against attribution by removal (claim:
    unlike attribution by removal, the gain still marks the answers that contradict)."""
    g = a.kinds == "ordinary"

    def score(s):
        return f"{auroc(a.scores[s][g], a.y[g]):.2f}"

    return [f"When the document agrees with memory ({g.sum()} ordinary items, {a.y[g].sum()} contradict): gain "
            f"{score('G')};",
            f"  removing the passage {score('LOO_ctx')}, ContextCite total {score('CC_tot')}; the answer "
            f"sentence {score('LOO_sent')}, {score('CC_sent')}"]


def _centres_lines(a):
    """The heads' centres for the span (claim: none tracks it; they lean towards the memory)."""
    largest = np.max(np.median(np.array([np.array(r["kappa"]).ravel() for r, p in zip(a.records, a.prim)
                                         if p]), 0))
    leaves, follows = a.lean(a.prim & a.y), a.lean(a.prim & ~a.y)
    return [f"No head's centre tracks the span: largest median κ {largest:.2f}; the heads' centres tracking "
            f"(AUROC) {a.A('T'):.2f}",
            f"  leverage nearest the memorised answer: {leaves['mem']:.2f} on answers that contradict, "
            f"{follows['mem']:.2f} on those that agree"]
