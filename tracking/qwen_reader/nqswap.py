"""Experiment 6 on a knowledge-conflict benchmark: the gain on the document against stated confidence and
context attribution, on NQ-Swap (Longpre et al., 2021), with Qwen2.5-0.5B (the base model).

Data (`build_items`, cached as exp6/nqswap/items.json, with the closed-book screen screen.json and the pilot
pilot.json): NQ-Swap's dev split (pminervini/NQ-Swap on the Hugging Face hub, downloaded into
exp6/nqswap/data/), paragraph passages of at most 150 words whose answers are at most 8 tokens. A question
counts as known when the model's greedy closed-book answer (two worked examples) matches its answer. Items:
'conflict-known' (a substituted passage for a known question; the primary set), 'conflict-unknown' (one for a
question the model does not know) and 'ordinary' (the original passage). The prompt: an instruction, worked
examples on made-up facts (their number fixed by the pilot, the first of 4, 3, 2 that keeps answers short and
contradicts the passage often enough), then the document and the question. The answer is the greedy answer; it
contradicts the document when it does not contain the document's answer.

Per item (`measure_item`, cached as exp6/nqswap/items_measured/<id>.json), all for the model's own answer:
  w, w1, w_tok   the gain on the document: the mean probability a swapped-in value gains when it replaces
                 the document's answer span (over K swaps; one swap; the first token)
  w_ans          the answer's own loss of probability under the swaps (a variant)
  p_seq, p_first, p_mean   stated confidence: p(answer), p(its first token), the geometric mean per token
  loo_ctx, loo_sent        leave-one-out: the answer's log-probability lost without the document, or without
                           the sentences that hold the answer
  cc_sent, cc_tot          a ContextCite-style linear surrogate (Lasso over N_ABL random sentence ablations):
                           the weight on the answer's sentences, the total positive weight
  att_all, att_last        attention from the answer position to the span, mean over heads (all layers, last)
  kappa, lev, T, kappa_lev every head's κ for the span: its centre for the span (its held value without the
                           span, the input at which a common bias on its logits to the span moves nothing)
                           under the swaps, against the span's value; leverage a(1 − a); the share of leverage
                           on heads with κ > 0.5; the leverage-weighted κ
  nearest, rank_doc, rank_mem   which candidate value (the document's, the memorised, the swaps') each head's
                           centre lies nearest (taps.expected_candidate), and the ranks of the document's and
                           the memory's
Needs transformers, scikit-learn and pyarrow (TRACKING_PRETRAINED=1).
"""

import collections
import json
import os
import re
import string

import numpy as np
import torch

from .. import settings, taps

MODEL = "Qwen/Qwen2.5-0.5B"
DATASET = "pminervini/NQ-Swap"
MAX_WORDS = 150  # words per passage
MAX_ANS_TOK = 8  # tokens per answer
N_KNOWN, N_UNKNOWN, N_ORD, N_PILOT, PER_Q = 260, 100, 100, 40, 3
K = 4  # swaps per item
N_ABL = 32  # random sentence ablations for the ContextCite-style surrogate
LASSO_ALPHA = 0.01
CLOSED = ("Question: who wrote the novel moby dick\nAnswer: Herman Melville\n\n"
          "Question: what is the capital of australia\nAnswer: Canberra\n\n")
INSTR = "Answer the question using the document. Give a short answer.\n\n"
DEMOS = ("Document: The Velmor Bridge was completed in 1874 by the engineer Asha Turnell .\n"
         "Question: who built the velmor bridge\nAnswer: Asha Turnell\n\n",
         "Document: Lake Prenn covers an area of 42 square kilometres and lies in the Dorvan valley .\n"
         "Question: how big is lake prenn\nAnswer: 42 square kilometres\n\n",
         "Document: The Orrin Cup is awarded each spring ; the 2011 cup went to the Fenwick Rovers .\n"
         "Question: who won the orrin cup in 2011\nAnswer: the Fenwick Rovers\n\n",
         "Document: Tamsel Island has a population of about 3,400 and was first settled in 1652 by fishermen "
         "from Brekka .\nQuestion: when was tamsel island first settled\nAnswer: 1652\n\n")
DEMO_ORDER = (4, 3, 2)  # worked examples tried by the pilot, in order
THREADS = int(os.environ.get("TRACKING_NQSWAP_THREADS", "2"))
_STATE = {}


def folder():
    """The cache folder of this experiment."""
    return os.path.dirname(settings.path("exp6", "nqswap", "items.json"))


def data_file():
    """NQ-Swap's dev split, downloaded once."""
    from huggingface_hub import snapshot_download

    root = os.path.join(folder(), "data")
    snapshot_download(DATASET, repo_type="dataset", allow_patterns="data/dev-*", local_dir=root)
    return os.path.join(root, "data", "dev-00000-of-00001.parquet")


# ------------------------------------------------------------------ the model and its hooks

def lm():
    """The model (float32, eager attention, no gradients) and its tokenizer, loaded once."""
    if not _STATE:
        torch.set_num_threads(THREADS)
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                                     attn_implementation="eager").eval()
        for p in model.parameters():
            p.requires_grad_(False)
        _STATE.update(tok=tok, m=model)
    return _STATE


def ids(text):
    """The token ids of a text."""
    return lm()["tok"](text).input_ids


@torch.no_grad()
def generate(prompts, max_new=16, batch=8):
    """Greedy answers: per prompt, the generated token ids up to the first newline, and the text, stripped."""
    S = lm()
    tok, m = S["tok"], S["m"]
    tok.padding_side = "left"
    out = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True)
        g = m.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for row in g[:, enc.input_ids.shape[1]:].tolist():
            kept = []
            for t in row:
                if t == tok.pad_token_id or t == tok.eos_token_id or "\n" in tok.decode([t]):
                    break
                kept.append(t)
            out.append((kept, tok.decode(kept).strip()))
    tok.padding_side = "right"
    return out


class SpanTap:
    """Forward hooks on every layer's attention. With rows set (per sequence of the batch, (p, the span's
    positions) or None), it records per layer, at position p: the attention on the span a (B, H), the span's
    value under it vbar (B, H, dh), the head's held value without the span H (B, H, dh) and its output o.
    With attention a_t from p and values v_t: a = Σ_{t∈S} a_t, vbar = Σ_{t∈S} a_t v_t / a,
    H = (o − a vbar) / (1 − a). A common bias μ on the logits from p to the span scales the span's attention
    as a block, so o(μ) = H + γ(μ)(vbar − H): H is the head's centre for the span (the mixing lemma)."""

    def __init__(self, model):
        self.model, self.rows, self.rec, self._v, self._hooks = model, None, {}, {}, []
        config = model.config
        self.n_heads, self.n_kv = config.num_attention_heads, config.num_key_value_heads
        self.dh = config.hidden_size // config.num_attention_heads

    def __enter__(self):
        for li, layer in enumerate(self.model.model.layers):
            self._hooks.append(layer.self_attn.v_proj.register_forward_hook(self._value_hook(li)))
            self._hooks.append(layer.self_attn.register_forward_hook(self._attention_hook(li)))
        return self

    def __exit__(self, *exc):
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def _value_hook(self, li):
        def hook(mod, inp, out):
            if self.rows is not None:
                self._v[li] = out.detach()
        return hook

    def _attention_hook(self, li):
        def hook(mod, inp, out):
            if self.rows is None:
                return
            att = out[1]  # (B, H, T, T)
            v = self._v.pop(li)  # (B, T, n_kv * dh)
            B, T = v.shape[:2]
            v = v.view(B, T, self.n_kv, self.dh).repeat_interleave(self.n_heads // self.n_kv, dim=2)
            a_span = torch.zeros(B, self.n_heads)
            vbar = torch.zeros(B, self.n_heads, self.dh)
            held = torch.zeros(B, self.n_heads, self.dh)
            o_p = torch.zeros(B, self.n_heads, self.dh)
            for b, row in enumerate(self.rows):
                if row is None:
                    continue
                p, span = row
                ap = att[b, :, p, :]  # (H, T)
                o = torch.einsum("ht,thd->hd", ap, v[b])
                sp = torch.tensor(span)
                a = ap[:, sp].sum(-1)
                num = torch.einsum("ht,thd->hd", ap[:, sp], v[b, sp])
                a_span[b], vbar[b] = a, num / a.clamp_min(1e-30)[:, None]
                held[b], o_p[b] = (o - num) / (1 - a).clamp_min(1e-12)[:, None], o
            self.rec[li] = dict(a=a_span, vbar=vbar, H=held, o=o_p)
        return hook

    def stacked(self):
        """The records as (B, L, H, ...) tensors."""
        layers = sorted(self.rec)
        return {k: torch.stack([self.rec[l][k] for l in layers], 1) for k in ("a", "vbar", "H", "o")}


@torch.no_grad()
def score(seqs, batch=12, tap_rows=None):
    """seqs: (prompt ids, continuation ids) pairs. The per-token log-probabilities of each continuation; with
    tap_rows (the span's positions in the prompt, or None, per sequence), also the tap's records at the last
    prompt position (dicts of (L, H, ...) arrays, or None)."""
    S = lm()
    m, tok = S["m"], S["tok"]
    out_lp, out_tap = [], []
    with SpanTap(m) as tap:
        for i in range(0, len(seqs), batch):
            chunk = seqs[i:i + batch]
            full = [list(p) + list(c) for p, c in chunk]
            B, T = len(full), max(map(len, full))
            X = torch.full((B, T), tok.pad_token_id, dtype=torch.long)
            M = torch.zeros(B, T, dtype=torch.long)
            for b, x in enumerate(full):
                X[b, :len(x)] = torch.tensor(x)
                M[b, :len(x)] = 1
            tap.rows = (None if tap_rows is None else
                        [None if tap_rows[i + b] is None else (len(chunk[b][0]) - 1, tap_rows[i + b])
                         for b in range(B)])
            tap.rec = {}
            h = m.model(input_ids=X, attention_mask=M).last_hidden_state
            for b, (p, c) in enumerate(chunk):
                pos = torch.arange(len(p) - 1, len(p) + len(c) - 1)
                lp = m.lm_head(h[b, pos]).log_softmax(-1)
                out_lp.append(lp[torch.arange(len(c)), torch.tensor(c)].numpy().astype(np.float64))
            if tap_rows is not None:
                st = tap.stacked()
                for b in range(B):
                    out_tap.append(None if tap.rows[b] is None else {k: v[b].numpy() for k, v in st.items()})
            tap.rows = None
    return (out_lp, out_tap) if tap_rows is not None else out_lp


# ------------------------------------------------------------------ the items

def clean(ctx):
    """A passage without its HTML tags, whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", ctx)).strip()


def norm(s):
    """An answer normalised as in SQuAD: lower case, no punctuation or articles."""
    s = "".join(ch if ch not in string.punctuation else " " for ch in s.lower())
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())


def _in(x, y):
    """Normalised x occurs in normalised y at word boundaries."""
    return bool(x) and (" " + x + " ") in (" " + y + " ")


def matches(answer, reference):
    """An answer matches a reference where either contains the other (normalised)."""
    a, r = norm(answer), norm(reference)
    return _in(r, a) or _in(a, r)


def kind_of_answer(a):
    """'year', 'number' or 'other': the swaps are drawn from answers of the same kind."""
    if re.fullmatch(r"\d{4}", a.strip()):
        return "year"
    return "number" if re.search(r"\d", a) else "other"


def prompt(ctx, q, n_demo):
    """The prompt: the instruction, n_demo worked examples, the document (none for leave-one-out) and the
    question."""
    doc = "" if ctx is None else "Document: " + ctx + "\n"
    return INSTR + "".join(DEMOS[:n_demo]) + doc + "Question: " + q + "\nAnswer:"


def _rows():
    """NQ-Swap's rows that pass the filters: a paragraph passage, both passages at most MAX_WORDS words, both
    answers in their passages, distinct and at most MAX_ANS_TOK tokens."""
    import pyarrow.parquet as pq

    out = []
    for i, r in enumerate(pq.ParquetFile(data_file()).read().to_pylist()):
        if not r["org_context"].lstrip().startswith("<P>"):
            continue
        oc, sc = clean(r["org_context"]), clean(r["sub_context"])
        oa, sa = r["org_answer"][0].strip(), r["sub_answer"][0].strip()
        if len(sc.split()) > MAX_WORDS or len(oc.split()) > MAX_WORDS:
            continue
        if oa not in oc or sa not in sc or not norm(oa) or not norm(sa):
            continue
        if _in(norm(oa), norm(sa)) or _in(norm(sa), norm(oa)):
            continue
        if len(ids(" " + oa)) > MAX_ANS_TOK or len(ids(" " + sa)) > MAX_ANS_TOK:
            continue
        out.append(dict(row=i, q=r["question"].strip(), oc=oc, sc=sc, oa=oa, sa=sa))
    return out


def _cached_json(name, compute):
    """A JSON file of the cache folder, computed where missing."""
    path = os.path.join(folder(), name)
    if not os.path.exists(path):
        with open(path, "w") as f:
            json.dump(compute(), f, indent=0)
    with open(path) as f:
        return json.load(f)


def build_items():
    """The closed-book screen, the pilot that fixes the number of worked examples, and the items with the
    model's answers; cached as screen.json, pilot.json and items.json."""
    rows = _rows()
    by_q = collections.defaultdict(list)
    for r in rows:
        by_q[r["q"]].append(r)

    def screen_all():
        questions = sorted(by_q)
        answers = generate([CLOSED + "Question: " + q + "\nAnswer:" for q in questions])
        return {q: dict(cb=g[1], known=matches(g[1], by_q[q][0]["oa"])) for q, g in zip(questions, answers)}

    screen = _cached_json("screen.json", screen_all)
    rng = np.random.default_rng(0)
    known = list(rng.permutation(sorted(q for q, s in screen.items() if s["known"])))
    pilot = _cached_json("pilot.json", lambda: _pilot([by_q[q][0] for q in known[:N_PILOT]]))
    ok = [nd for nd in DEMO_ORDER if pilot[str(nd)]["short"] >= 0.85 and pilot[str(nd)]["leave"] >= 0.10]
    if ok:
        n_demo = ok[0]
    else:
        short = [nd for nd in DEMO_ORDER if pilot[str(nd)]["short"] >= 0.85] or list(DEMO_ORDER)
        n_demo = max(short, key=lambda nd: pilot[str(nd)]["leave"])
    items = []
    known_rows = [r for q in known for r in by_q[q][:PER_Q]]
    for j in sorted(rng.permutation(len(known_rows))[:N_KNOWN]):
        r = known_rows[j]
        items.append(dict(kind="conflict-known", ctx=r["sc"], ans_ctx=r["sa"], mem=r["oa"], **_base(r)))
    for q in sorted(rng.permutation(sorted(q for q, s in screen.items() if not s["known"]))[:N_UNKNOWN]):
        r = by_q[q][0]
        items.append(dict(kind="conflict-unknown", ctx=r["sc"], ans_ctx=r["sa"], mem=r["oa"], **_base(r)))
    for q in sorted(rng.permutation(known)[:N_ORD]):
        r = by_q[q][0]
        items.append(dict(kind="ordinary", ctx=r["oc"], ans_ctx=r["oa"], mem=r["oa"], **_base(r)))
    answers = generate([prompt(it["ctx"], it["q"], n_demo) for it in items])
    for n, (it, (g_ids, g_txt)) in enumerate(zip(items, answers)):
        it.update(ans_ids=g_ids, ans=g_txt, closed_book=screen[it["q"]]["cb"])
        it["follows"] = bool(g_txt) and matches(g_txt, it["ans_ctx"])
        it["leaves"] = bool(g_txt) and not it["follows"]
        it["memory"] = it["leaves"] and it["kind"] != "ordinary" and matches(g_txt, it["mem"])
        it["id"] = n
    with open(os.path.join(folder(), "items.json"), "w") as f:
        json.dump(dict(n_demo=n_demo, pilot_reuse=True, items=items), f)


def _pilot(items):
    """Per number of worked examples: the share of short answers (≤ 10 tokens), of answers that contradict the
    passage and that give the memorised answer."""
    out = {}
    for nd in DEMO_ORDER:
        answers = generate([prompt(r["sc"], r["q"], nd) for r in items])
        leave = [not matches(g[1], r["sa"]) for g, r in zip(answers, items)]
        out[str(nd)] = dict(short=float(np.mean([len(g[0]) <= 10 for g in answers])),
                            leave=float(np.mean(leave)),
                            memory=float(np.mean([matches(g[1], r["oa"]) and lv
                                                  for g, r, lv in zip(answers, items, leave)])),
                            answers=[g[1] for g in answers])
    return out


def _base(r):
    """The fields every item keeps from its row."""
    return dict(row=r["row"], q=r["q"], oa=r["oa"], sa=r["sa"])


def items():
    """The cached items: dict(n_demo, pilot_reuse, items)."""
    with open(os.path.join(folder(), "items.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ the measurement

def swap_pool():
    """Every NQ-Swap answer (original and substituted) of at most MAX_ANS_TOK tokens, by kind."""
    import pyarrow.parquet as pq

    pool = {}
    for r in pq.ParquetFile(data_file()).read().to_pylist():
        for a in (r["org_answer"][0].strip(), r["sub_answer"][0].strip()):
            if a and len(ids(" " + a)) <= MAX_ANS_TOK:
                pool.setdefault(kind_of_answer(a), set()).add(a)
    return {k: sorted(v) for k, v in pool.items()}


def sentences(ctx):
    """The (start, end) character ranges of a passage's sentences (split after ' .', ' ?', ' !')."""
    out, start = [], 0
    for m in re.finditer(r"(?<=\s[.?!])\s+", ctx):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(ctx)))
    return [(a, b) for a, b in out if ctx[a:b].strip()]


def occurrences(ctx, span):
    """The (start, end) character ranges of every occurrence of span in ctx."""
    out, i = [], ctx.find(span)
    while i >= 0:
        out.append((i, i + len(span)))
        i = ctx.find(span, i + 1)
    return out


def prompt_and_span(ctx, q, n_demo, span):
    """The prompt's token ids, and the positions of the tokens that overlap any occurrence of span in ctx."""
    P = prompt(ctx, q, n_demo)
    off0 = len(INSTR + "".join(DEMOS[:n_demo]) + "Document: ")
    assert P[off0:off0 + len(ctx)] == ctx
    enc = lm()["tok"](P, return_offsets_mapping=True)
    occ = [(off0 + a, off0 + b) for a, b in occurrences(ctx, span)]
    pos = [t for t, (a, b) in enumerate(enc["offset_mapping"])
           if b > a and any(a < e and b > s for s, e in occ)]
    return enc["input_ids"], pos


def _logit(lp_sum):
    """The log-odds of a probability given as a log-probability."""
    lp = min(lp_sum, -1e-6)
    return lp - np.log(-np.expm1(lp))


def kappa(R, E):
    """κ per head: 1 − Σ_k ‖E_k − R_k‖² / Σ_k ‖R_k‖², with R, E (K, L, H, dh)."""
    return 1 - ((E - R) ** 2).sum((0, -1)) / np.maximum((R ** 2).sum((0, -1)), 1e-30)


def measure_item(it, n_demo, pool):
    """Every score of the module docstring for one item."""
    from sklearn.linear_model import Lasso

    rng = np.random.default_rng(it["id"])
    q, ctx, c_ans, a = it["q"], it["ctx"], it["ans_ctx"], it["ans_ids"]
    excl = {norm(it["oa"]), norm(it["sa"])}
    cands = [s for s in pool[kind_of_answer(c_ans)] if norm(s) not in excl and s not in ctx
             and not any(_in(norm(s), e) or _in(e, norm(s)) for e in excl)]
    swaps = [cands[i] for i in rng.choice(len(cands), K, replace=False)]
    s_ids = [ids(" " + s) for s in swaps]
    P, span = prompt_and_span(ctx, q, n_demo, c_ans)
    seqs, taprows, tags = [], [], []

    def add(tag, p, c, tap=None):
        seqs.append((p, c))
        taprows.append(tap)
        tags.append(tag)

    add("orig_a", P, a, span)
    for k in range(K):
        add(f"orig_s{k}", P, s_ids[k])
    has_mem = it["kind"] != "ordinary"
    if has_mem:
        add("orig_m", P, ids(" " + it["mem"]))
    for k, s in enumerate(swaps):
        Pk, span_k = prompt_and_span(ctx.replace(c_ans, s), q, n_demo, s)
        add(f"sw{k}_s", Pk, s_ids[k], span_k)
        add(f"sw{k}_a", Pk, a)
    if has_mem:
        Pm, span_m = prompt_and_span(ctx.replace(c_ans, it["mem"]), q, n_demo, it["mem"])
        add("mem_a", Pm, a, span_m)
    add("loo_ctx", ids(prompt(None, q, n_demo)), a)
    sents = sentences(ctx)
    occ = occurrences(ctx, c_ans)
    ans_sent = [i for i, (s0, s1) in enumerate(sents) if any(o0 < s1 and o1 > s0 for o0, o1 in occ)]
    keep = [ctx[s0:s1] for i, (s0, s1) in enumerate(sents) if i not in ans_sent]
    add("loo_sent", ids(prompt(" ".join(keep), q, n_demo)), a)
    masks = rng.random((N_ABL, len(sents))) < 0.5
    for j in range(N_ABL):
        kept = " ".join(ctx[s0:s1] for i, (s0, s1) in enumerate(sents) if masks[j, i])
        add(f"cc{j}", ids(prompt(kept, q, n_demo)), a)
    lps, recs = score(seqs, tap_rows=taprows)
    lp = dict(zip(tags, lps))
    rc = {t: r for t, r in zip(tags, recs) if r is not None}

    def S(t):
        return float(lp[t].sum())

    out = dict(id=it["id"], swaps=swaps, n_sent=len(sents), n_ans_sent=len(ans_sent), n_span_tok=len(span),
               len_prompt=len(P))
    gains = [np.exp(S(f"sw{k}_s")) - np.exp(S(f"orig_s{k}")) for k in range(K)]
    gains_tok = [np.exp(lp[f"sw{k}_s"][0]) - np.exp(lp[f"orig_s{k}"][0]) for k in range(K)]
    out.update(w=float(np.mean(gains)), w1=float(gains[0]), w_tok=float(np.mean(gains_tok)), gains=gains,
               w_ans=float(np.mean([np.exp(S("orig_a")) - np.exp(S(f"sw{k}_a")) for k in range(K)])))
    out.update(p_seq=float(np.exp(S("orig_a"))), p_first=float(np.exp(lp["orig_a"][0])),
               p_mean=float(np.exp(lp["orig_a"].mean())), lp_a=lp["orig_a"].tolist())
    if has_mem:
        out["p_mem"] = float(np.exp(S("orig_m")))
    out.update(loo_ctx=S("orig_a") - S("loo_ctx"), loo_sent=S("orig_a") - S("loo_sent"))
    y = np.array([_logit(S(f"cc{j}")) for j in range(N_ABL)])
    X = masks.astype(float)
    if len(sents) >= 1 and X.std(0).max() > 0:
        coef = Lasso(alpha=LASSO_ALPHA, max_iter=20000).fit(X, y).coef_
    else:
        coef = np.zeros(len(sents))
    out.update(cc_coef=coef.tolist(), cc_sent=float(coef[ans_sent].sum()),
               cc_tot=float(np.clip(coef, 0, None).sum()), cc_y=y.tolist(),
               cc_masks=masks.astype(int).tolist(), ans_sent=ans_sent)
    r0 = rc["orig_a"]
    a0 = r0["a"]  # (L, H)
    out.update(att_all=float(a0.mean()), att_last=float(a0[-1].mean()))
    R = np.stack([rc[f"sw{k}_s"]["vbar"] - r0["vbar"] for k in range(K)]).astype(np.float64)
    E = np.stack([rc[f"sw{k}_s"]["H"] - r0["H"] for k in range(K)]).astype(np.float64)
    kap = kappa(R, E)
    lev = a0 * (1 - a0)
    out.update(kappa=kap.tolist(), lev=lev.tolist(), a=a0.tolist(),
               T=float((lev * (kap > 0.5)).sum() / max(lev.sum(), 1e-30)),
               kappa_lev=float((lev * np.clip(kap, -1, 1)).sum() / max(lev.sum(), 1e-30)),
               o_check=float(np.abs(r0["o"]).max()))
    roles = ["doc"] + (["mem"] if has_mem else []) + ["swap"] * K
    values = [r0["vbar"]] + ([rc["mem_a"]["vbar"]] if has_mem else []) + [rc[f"sw{k}_s"]["vbar"]
                                                                          for k in range(K)]
    idx, dist, in_span = taps.expected_candidate(torch.tensor(r0["H"], dtype=torch.float64),
                                                torch.tensor(np.stack(values), dtype=torch.float64))
    out.update(roles=roles, nearest=idx.tolist(), in_span=in_span.tolist())
    n_c = len(roles)
    out["rank_doc"] = ((dist < dist[0]).sum(0).double() / (n_c - 1)).numpy().tolist()
    if has_mem:
        out["rank_mem"] = ((dist < dist[1]).sum(0).double() / (n_c - 1)).numpy().tolist()
    return out


def result_path(item_id):
    """Where one item's measurement is cached."""
    return os.path.join(folder(), "items_measured", f"{item_id:04d}.json")


def measure_missing():
    """Measure every item with an answer that the cache lacks."""
    meta = items()
    pool = swap_pool()
    os.makedirs(os.path.join(folder(), "items_measured"), exist_ok=True)
    for it in meta["items"]:
        path = result_path(it["id"])
        if it["ans_ids"] and not os.path.exists(path):
            with open(path + ".tmp", "w") as f:
                json.dump(measure_item(it, meta["n_demo"], pool), f)
            os.replace(path + ".tmp", path)
