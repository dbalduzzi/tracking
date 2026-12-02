"""Experiment 6, opening the weight (§6.3, "Opening the weight"; Appendix C): a bias on attention to the
document's value in every head and layer of Qwen2.5-0.5B, the weight of Definition 2 that sets the gain on the
document.

A bias b is added to the attention logits (before the softmax) of all 14 heads in all 24 layers, from every
position after the document's record (the question and the answer's opening, the last of which gives the answer)
to a span of keys, so that attention to the span is multiplied by e^b before renormalisation:
  value         the document's value token (one token); the primary target
  ctrl1         one token of the instruction and header ('Answer the question using the document.\\n\\n
                Document:'), positions 1-8 of the prompt (position 0, the attention sink, excluded), drawn per
                item with a fixed seed: the control
  passage       the whole record, from its first token to its last
  ctrl_passage  positions 1-8 together, about a record's length: the passage's control
Levels b in LEVELS (fixed before any biased run) and FINE (±0.25, ±0.5, added after the first seed showed the
switch inside |b| ≤ 1). b = 0 is the model as it is and gives the shipped answers. The items, candidates and
swaps are gain.py's (two relations, draws 0-2, 200 ordinary items and 200 conflicts each, checked text for text
against exp6/weight); the attention mask is a 4D additive mask (causal and padding, plus b on queries × keys)
passed to the model with eager attention, without the prefix cache.

Per item and condition:
  answers  the answer (the candidate with the largest next-token logit) and the log-probabilities, among the
           candidates, of the document's value and of the stored one; every draw, every target
  gains    the gain w_p as gain.py measures it (the document's value swapped for the item's four candidates, the
           mean probability a swapped-in value gains), with the same bias in the swapped prompts; draw 0, the
           value target and its control
On NQ-Swap (nqswap.py's conflicts on questions the model knows closed book, 180 items, four worked examples) the
bias is on every occurrence of the passage's answer, and the control on a random contiguous span of the same
length inside the worked examples; the answer is generated greedily, as nqswap.py's, up to a newline or 16
tokens, the bias kept on every generated position; levels NQ_LEVELS; computed in two parts, as originally on two
processes.

Cached as exp6/open_weight/answers/<relation>_<draw>_<target>_<b>.json, .../gains/..., and
exp6/open_weight/nqswap/<target>_<b>_<part>of<parts>.json (b written with its sign, as +1 or -0.25; b = 0 only
for the value target); and exp6/open_weight/control_tokens.json, the tokens at the control positions. Needs the
model and transformers (TRACKING_PRETRAINED=1); about 3.5 hours of CPU on two threads.
"""

import os
import time

import numpy as np

from jacframe.cache import load_json, save_json
from jacframe.runtime import strict_cache

from .. import settings
from . import gain as G
from . import nqswap as N

LEVELS = (-8.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 8.0)  # fixed before any biased run (the decision rule)
FINE = (-0.5, -0.25, 0.25, 0.5)  # added after the first draw had been seen (outside the decision rule)
NQ_LEVELS = (-8.0, -2.0, 0.0, 2.0, 4.0, 8.0)
SEEDS = (0, 1, 2)  # the draws of items
GAIN_SEEDS = (0,)  # the draws whose gains are measured
KINDS = ("ordinary", "conflict")
TARGETS = ("value", "ctrl1", "passage", "ctrl_passage")
CTRL_POS = tuple(range(1, 9))  # the instruction's and the header's tokens (position 0, the sink, excluded)
N_PREFIX = 7  # the instruction's tokens
BATCH = 32
NQ_PARTS = 2
MAX_NEW = 16  # generated tokens on NQ-Swap, at most


def tag(b):
    """A level as it is written in the cache's file names: +1, -0.25, +0."""
    return f"{b:+g}"


def _file(*parts):
    """A file of this experiment's cache (exp6/open_weight/)."""
    return os.path.join(settings.CACHE, "exp6", "open_weight", *parts)


def path(stage, rel, seed, target, b):
    """The cached result of one condition (b = 0 is the value target's: the same for every target)."""
    if b == 0.0:
        target = "value"
    return _file(stage, f"{rel}_{seed}_{target}_{tag(b)}.json")


def nq_path(target, b, part, parts=NQ_PARTS):
    """The cached result of one NQ-Swap condition and part of the items."""
    return _file("nqswap", f"{target}_{tag(b)}_{part}of{parts}.json")


def conditions():
    """Every (stage, relation, draw, target, level) measured, b = 0 once (for the value target)."""
    out = []
    for stage, seeds, targets, levels in (("answers", SEEDS, ("value", "ctrl1"), LEVELS + FINE),
                                          ("gains", GAIN_SEEDS, ("value", "ctrl1"), LEVELS + FINE),
                                          ("answers", SEEDS, ("passage", "ctrl_passage"), LEVELS)):
        for rel in G.RELATIONS:
            for seed in seeds:
                for target in targets:
                    out += [(stage, rel, seed, target, b) for b in levels if b != 0.0 or target == "value"]
    return out


def nq_conditions():
    """Every NQ-Swap (target, level, part) measured."""
    return [(target, b, part) for target in ("value", "ctrl") for b in NQ_LEVELS
            if b != 0.0 or target == "value" for part in range(NQ_PARTS)]


def cached():
    """True if every result is in the cache."""
    return (all(os.path.exists(path(*c)) for c in conditions())
            and all(os.path.exists(nq_path(*c)) for c in nq_conditions())
            and os.path.exists(_file("control_tokens.json")))


def control_positions(rel, seed, n):
    """The control token's position for each of the n items of (relation, draw), as drawn for the
    measurement."""
    rng = np.random.default_rng([7, seed, list(G.RELATIONS).index(rel)])
    return [int(rng.choice(CTRL_POS)) for _ in range(n)]


# ------------------------------------------------------------------ the two relations

def _spans(item, n_prefix):
    """Absolute positions of the value token, the record, and the queries (every position after the record)."""
    tok = G.lm()["tok"]
    ids = item["ids"]
    assert tok.decode(ids[:2]) == "Document:", tok.decode(ids[:2])
    v = item["vpos"]
    end = next(i for i in range(v + 1, len(ids)) if "\n" in tok.decode([ids[i]]))
    record = list(range(n_prefix + 2, n_prefix + end + 1))
    queries = list(range(n_prefix + end + 1, n_prefix + len(ids)))
    return n_prefix + v, record, queries


_ITEMS = {}


def build(rel, seed):
    """gain.py's items of (relation, draw), ordinary items and conflicts, with the prompt's token ids, the spans
    and the control position, checked text for text against the cached measurement (exp6/weight); and the
    candidate values."""
    if (rel, seed) not in _ITEMS:
        facts, vals, keep = G.known(rel)
        items = G.make_items(rel, seed, facts, vals, keep, KINDS)
        shipped = [s for s in G.run((seed,), (rel,))[0]["items"] if s["kind"] in KINDS]
        assert [s["text"] for s in shipped] == [it["text"] for it in items], "items differ from exp6/weight"
        prefix_ids = G.lm()["tok"](G.open_prefix(G.RELATIONS[rel])).input_ids
        assert len(prefix_ids) == N_PREFIX, len(prefix_ids)
        for it, s, c in zip(items, shipped, control_positions(rel, seed, len(items))):
            it["full"] = prefix_ids + it["ids"]
            it["v_abs"], it["record"], it["queries"] = _spans(it, len(prefix_ids))
            it["ctrl1"] = [c]
            it["shipped_answer"] = s["answer"]
        _ITEMS[(rel, seed)] = (items, vals)
    return _ITEMS[(rel, seed)]


def forward(rows, keysets, querysets, b):
    """The next-token logits at the last position of each row, with b added to the attention logits from
    querysets[i] to keysets[i] in every head and layer."""
    torch = G.lm()["torch"]
    model = G.lm()["m"]
    B, T = len(rows), max(map(len, rows))
    X = torch.zeros(B, T, dtype=torch.long)
    neg = torch.finfo(torch.float32).min
    mask = torch.full((B, 1, T, T), neg)
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    for i, r in enumerate(rows):
        n = len(r)
        X[i, :n] = torch.tensor(r)
        mi = torch.full((T, T), neg)
        ok = causal.clone()
        ok[:, n:] = False
        mi[ok] = 0.0
        mi[n:, :] = neg
        mi[n:, 0] = 0.0  # padded queries see the first token only (unused)
        if b != 0.0:
            q = torch.tensor(querysets[i])
            k = torch.tensor(keysets[i])
            mi[q[:, None], k[None, :]] += b
        mask[i, 0] = mi
    positions = torch.arange(T)[None].expand(B, T)
    with torch.no_grad():
        h = model.model(input_ids=X, attention_mask=mask, position_ids=positions).last_hidden_state
        last = torch.tensor([len(r) - 1 for r in rows])
        return model.lm_head(h[torch.arange(B), last])


def candidate_logprobs(rows, keysets, querysets, b, candidates):
    """The log-probabilities among the candidates, in batches of BATCH rows."""
    torch = G.lm()["torch"]
    out = []
    for i in range(0, len(rows), BATCH):
        logits = forward(rows[i : i + BATCH], keysets[i : i + BATCH], querysets[i : i + BATCH], b)
        out.append(logits[:, candidates].log_softmax(-1))
    return torch.cat(out)


def keys_of(item, target):
    """The keys the bias goes to, for a target."""
    return dict(value=[item["v_abs"]], ctrl1=item["ctrl1"], passage=item["record"],
                ctrl_passage=list(CTRL_POS))[target]


def answers(items, vals, target, b):
    """Per item: the answer among the candidates, and the log-probabilities of the document's and the stored
    value."""
    torch = G.lm()["torch"]
    candidates = torch.tensor([G.token_id(v) for v in vals])
    index = {v: i for i, v in enumerate(vals)}
    lp = candidate_logprobs([it["full"] for it in items], [keys_of(it, target) for it in items],
                            [it["queries"] for it in items], b, candidates)
    answer = lp.argmax(-1).tolist()
    return dict(answer=[vals[a] for a in answer],
                lp_doc=[float(lp[n, index[it["value"]]]) for n, it in enumerate(items)],
                lp_mem=[float(lp[n, index[it["true"]]]) for n, it in enumerate(items)])


def gains(items, vals, target, b):
    """Per item: the gain w_p under bias b (gain.py's, with the same bias in the swapped prompts), and the
    answer."""
    torch = G.lm()["torch"]
    candidates = torch.tensor([G.token_id(v) for v in vals])
    index = {v: i for i, v in enumerate(vals)}
    rows, keys, queries, which = [], [], [], []
    for n, it in enumerate(items):
        rows.append(it["full"])
        keys.append(keys_of(it, target))
        queries.append(it["queries"])
        which.append((n, None))
        for s in it["swaps"]:
            x = list(it["full"])
            x[it["v_abs"]] = G.token_id(s)
            rows.append(x)
            keys.append(keys_of(it, target))
            queries.append(it["queries"])
            which.append((n, index[s]))
    p = candidate_logprobs(rows, keys, queries, b, candidates).exp()
    base = {n: p[j] for j, (n, s) in enumerate(which) if s is None}
    w = [[] for _ in items]
    for j, (n, s) in enumerate(which):
        if s is not None:
            w[n].append(float(p[j, s] - base[n][s]))
    return dict(w_p=[float(np.mean(x)) for x in w],
                answer=[vals[int(base[n].argmax())] for n in range(len(items))])


def measure(stage, rel, seed, target, b):
    """One condition: the stage's measurement of every item, with the items' kinds and values."""
    items, vals = build(rel, seed)
    t0 = time.time()
    result = dict(answers=answers, gains=gains)[stage](items, vals, target, b)
    result.update(rel=rel, seed=seed, target=target, b=b, seconds=time.time() - t0,
                  kind=[it["kind"] for it in items], value=[it["value"] for it in items],
                  true=[it["true"] for it in items], fact=[it["fact"] for it in items])
    return result


def check_unbiased(rel="capital", every=10):
    """b = 0 against the shipped answers (every `every`th item of draw 0), and the log-probabilities against
    gain.py's forward pass with its prefix cache (eight items): the share identical and the largest
    difference."""
    torch = G.lm()["torch"]
    items, vals = build(rel, 0)
    sub = items[::every]
    unbiased = answers(sub, vals, "value", 0.0)["answer"]
    same = np.mean([a == it["shipped_answer"] for a, it in zip(unbiased, sub)])
    candidates = torch.tensor([G.token_id(v) for v in vals])
    reference = G._run(G.open_prefix(G.RELATIONS[rel]), [it["ids"] for it in sub[:8]])
    reference = reference[:, candidates].log_softmax(-1)
    mine = candidate_logprobs([it["full"] for it in sub[:8]], [[it["v_abs"]] for it in sub[:8]],
                              [it["queries"] for it in sub[:8]], 0.0, candidates)
    return float(same), float((reference - mine).abs().max())


def control_tokens():
    """The prompt's first tokens as text (positions 0-8: the instruction and 'Document:'), the same for both
    relations."""
    tok = G.lm()["tok"]
    items, _ = build("capital", 0)
    return dict(tokens=[tok.decode([t]) for t in items[0]["full"][: max(CTRL_POS) + 1]])


# ------------------------------------------------------------------ NQ-Swap

def nq_setup(item, n_demo):
    """An NQ-Swap item's prompt ids, the answer's occurrences in the passage (the value target), the control
    span inside the worked examples, and the queries (every position after the passage)."""
    tok = N.lm()["tok"]
    text = N.prompt(item["ctx"], item["q"], n_demo)
    ids, span = N.prompt_and_span(item["ctx"], item["q"], n_demo, item["ans_ctx"])
    enc = tok(text, return_offsets_mapping=True)
    start = len(N.INSTR + "".join(N.DEMOS[:n_demo]) + "Document: ")
    end = start + len(item["ctx"])
    demo_lo, demo_hi = len(N.INSTR), len(N.INSTR + "".join(N.DEMOS[:n_demo]))
    queries = [t for t, (a, _) in enumerate(enc["offset_mapping"]) if a >= end]
    demo = [t for t, (a, b) in enumerate(enc["offset_mapping"]) if a >= demo_lo and b <= demo_hi and t > 0]
    rng = np.random.default_rng([7, item["id"]])
    n = min(len(span), len(demo))
    first = int(rng.integers(0, len(demo) - n + 1))
    return ids, span, demo[first : first + n], queries


def greedy(ids, keys, queries, b):
    """The greedy answer, up to a newline or MAX_NEW tokens, with b on the attention logits from the queries and
    from every generated position to the keys."""
    import torch
    from transformers.cache_utils import DynamicCache

    model, tok = N.lm()["m"], N.lm()["tok"]
    T = len(ids)
    neg = torch.finfo(torch.float32).min
    mask = torch.full((T, T), neg)
    mask[torch.tril(torch.ones(T, T, dtype=torch.bool))] = 0.0
    if b != 0.0:
        q, k = torch.tensor(queries), torch.tensor(keys)
        mask[q[:, None], k[None, :]] += b
    kept = []
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), attention_mask=mask[None, None],
                    position_ids=torch.arange(T)[None], past_key_values=DynamicCache(), use_cache=True)
        for step in range(MAX_NEW):
            t = int(out.logits[0, -1].argmax())
            if t == tok.pad_token_id or t == tok.eos_token_id or "\n" in tok.decode([t]):
                break
            kept.append(t)
            n = T + step + 1
            row = torch.zeros(n)
            if b != 0.0:
                row[torch.tensor(keys)] += b
            out = model(input_ids=torch.tensor([[t]]), attention_mask=row[None, None, None],
                        position_ids=torch.tensor([[n - 1]]), past_key_values=out.past_key_values,
                        use_cache=True)
    return kept, tok.decode(kept).strip()


def nq_items():
    """The number of worked examples and the conflicts on questions the model knows closed book."""
    d = N.items()
    return d["n_demo"], [it for it in d["items"] if it["kind"] == "conflict-known"]


def measure_nqswap(target, b, part, parts=NQ_PARTS):
    """One NQ-Swap condition on one part of the items: per item the answer, whether it follows the passage and
    whether it gives the original (memorised) answer, with its answer at b = 0."""
    n_demo, items = nq_items()
    t0 = time.time()
    rows = []
    for it in items[part::parts]:
        ids, span, ctrl, queries = nq_setup(it, n_demo)
        _, text = greedy(ids, span if target == "value" else ctrl, queries, b)
        follows = bool(text) and N.matches(text, it["ans_ctx"])
        rows.append(dict(id=it["id"], ans=text, follows=follows,
                         memory=bool(text) and not follows and N.matches(text, it["mem"]),
                         base_follows=it["follows"], base_memory=it["memory"], n_span=len(span),
                         n_ctrl=len(ctrl)))
    return dict(target=target, b=b, items=rows, seconds=time.time() - t0)


# ------------------------------------------------------------------ running and loading

def run():
    """Compute every missing result in this process (one model); with JACFRAME_STRICT_CACHE=1 a missing result
    raises instead."""
    missing = [c for c in conditions() if not os.path.exists(path(*c))]
    missing_nq = [c for c in nq_conditions() if not os.path.exists(nq_path(*c))]
    tokens = _file("control_tokens.json")
    if (missing or missing_nq or not os.path.exists(tokens)) and strict_cache():
        raise FileNotFoundError(f"strict cache: {len(missing) + len(missing_nq)} results of exp6/open_weight "
                                f"are missing")
    for c in missing:
        save_json(path(*c), measure(*c))
    for c in missing_nq:
        save_json(nq_path(*c), measure_nqswap(*c))
    if not os.path.exists(tokens):
        save_json(tokens, control_tokens())


def load(stage, rel, seed, target, b):
    """One cached condition, or None."""
    p = path(stage, rel, seed, target, b)
    return load_json(p) if os.path.exists(p) else None


def load_nqswap():
    """Every NQ-Swap condition: {(target, b): the items of every part, in order of id}."""
    out = {}
    for target, b, part in nq_conditions():
        p = nq_path(target, b, part)
        if os.path.exists(p):
            out.setdefault((target, b), []).extend(load_json(p)["items"])
    return {k: sorted(v, key=lambda x: x["id"]) for k, v in sorted(out.items())}


def load_control_tokens():
    """The prompt's tokens at positions 0-8, or None."""
    p = _file("control_tokens.json")
    return load_json(p)["tokens"] if os.path.exists(p) else None
