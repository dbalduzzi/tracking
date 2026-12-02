"""Experiment 1 on ordinary text: do pretrained heads know a name the text repeats? The paper reports the
measurement at the token before a repeated name (Figure 6b, pretrained/prefix/), which uses the helpers here.

Contexts (`build_contexts`, cached as pretrained/names/contexts.json): 300 WikiText-2 windows of 256 tokens
(Salesforce/wikitext, wikitext-2-raw-v1, all three splits, downloaded from the Hugging Face hub into
pretrained/names/wikitext/), each naming one proper noun, a single token in both tokenizers, at least three
times. The cause is a consistent rename of every mention to another one-token proper noun; the controls are a
swap of one unrelated lower-case word before the first query (U) and a rename of the newest earlier mention
alone (S). A query site is a later mention with at least two earlier ones (the last six per context).

Measurement (`measure`, cached as pretrained/names/<model>_<revision>.npz): every head of Pythia-70m and -160m
(deduplicated, at their public checkpoints) and Qwen2.5-0.5B, at every site, classed as weighing or selecting
by frames.site_class with the earlier mentions as the items; its held value without each earlier mention j,
v_{−j}, the centre of the frame whose weight is its logit on j, compared with that mention's value (κ of
Definition 3 in the head's input metric, ‖P_E y‖² = Δvᵀ (W Wᵀ)⁻¹ Δv for E the row space of the head's value
map W). Per (site, layer, head):
  cls          the site class (0 weigh, 1 concentrated, 2 elsewhere, 3 single; frames.site_class)
  mass, sink   attention from the query on the items (the earlier mentions), and on position 0
  self         attention from the query on itself (the current mention)
  aj_new       attention on the newest earlier mention
  num, den     Σ_j over the earlier mentions with leverage (1 − a_j ≥ LEV_MIN) of ‖P_E(∂_u x̂_j − ∂_u x_j)‖²
               and ‖P_E ∂_u x_j‖² under the consistent rename u (∂_u x̂_j the held value's response, ∂_u x_j
               the value's)
  num_e, den_e the same in the Euclidean metric on values
  nf, df       the same, counting j only where also a_j ≥ A_MIN (the gain unsaturated at zero too)
  nq, dq       the token-time frame at the query itself (j = q)
  nn, dn       j = the newest earlier mention only
  nu, du       control U: the unrelated word's own token
  ns, ds       control S (the last site only, else nan): the one-mention rename, j = that mention
  nsr, dsr     the consistent rename at the same site and token as control S
and per head the previous-token, prefix-matching (induction) and duplicate-token scores on repeated random
words, and 'check', the largest relative error of the recorded heads' outputs. A head's κ pools num and den
over its sites.

Needs transformers and the models from the Hugging Face hub (TRACKING_PRETRAINED=1).
"""

import collections
import json
import os
import re
import time

import numpy as np
import torch

from .. import frames, settings

MODELS = {"pythia-70m": "EleutherAI/pythia-70m-deduped", "pythia-160m": "EleutherAI/pythia-160m-deduped",
          "qwen": "Qwen/Qwen2.5-0.5B"}
TOKENIZERS = {"pythia": "EleutherAI/pythia-70m-deduped", "qwen": "Qwen/Qwen2.5-0.5B"}
WINDOW = 256  # tokens per context (Pythia's tokenizer)
MAX_WINDOWS = 3  # windows per article
N_CONTEXTS = 300
MAX_SITES = 6  # query sites per context: its last six later mentions
CLASSES = ("weigh", "concentrated", "elsewhere", "single")
LEV_MIN = 0.05  # an earlier mention j counts in κ only where the head has leverage on it: 1 − a_j ≥ LEV_MIN
A_MIN = 0.01  # ... and, for nf/df, where its gain is unsaturated at zero too: a_j ≥ A_MIN
RIDGE = 1e-6  # relative ridge on W Wᵀ before its inverse
EXCLUDE = set("""January February March April May June July August September October November December
Monday Tuesday Wednesday Thursday Friday Saturday Sunday The This That These Those There Their They He She It
His Her Its In On At By For From With After Before During When While Although However But And Also""".split())


def folder():
    """The cache folder of this measurement."""
    return os.path.dirname(settings.path("pretrained", "names", "contexts.json"))


def result_path(model_key, rev):
    """Where one model's measurement is cached."""
    return os.path.join(folder(), f"{model_key}_{rev}.npz")


# ------------------------------------------------------------------ the contexts

def _corpus():
    """WikiText-2 raw (train, validation, test) as a list of articles, detokenised; downloaded once."""
    import pandas as pd
    from huggingface_hub import snapshot_download

    root = os.path.join(folder(), "wikitext")
    snapshot_download("Salesforce/wikitext", repo_type="dataset", allow_patterns="wikitext-2-raw-v1/*",
                      local_dir=root)
    lines = []
    for split in ("train", "validation", "test"):
        lines += list(pd.read_parquet(os.path.join(root, "wikitext-2-raw-v1",
                                                   f"{split}-00000-of-00001.parquet"))["text"])
    articles, current = [], []
    for line in lines:
        if re.match(r"^ = [^=].* = \n$", line):
            if current:
                articles.append("".join(current))
            current = []
            continue
        if re.match(r"^ = = ", line) or not line.strip():
            continue
        current.append(line.strip() + "\n")
    if current:
        articles.append("".join(current))
    return [_detokenise(a) for a in articles]


def _detokenise(text):
    """Undo WikiText's tokenisation of punctuation (the usual detokeniser)."""
    text = text.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    text = re.sub(r" ([,.;:!?)\]])", r"\1", text)
    text = re.sub(r"([(\[]) ", r"\1", text)
    text = text.replace(" 's", "'s").replace(" n't", "n't").replace(" 'd", "'d").replace(" 've", "'ve")
    return re.sub(r'" (.*?) "', r'"\1"', text)


def _one_token(tok, word):
    """The id of ' word' if it is a single token, else None."""
    ids = tok(" " + word, add_special_tokens=False).input_ids
    return ids[0] if len(ids) == 1 else None


def _count(text, word):
    """The whole-word occurrences of word in text."""
    return len(re.findall(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])", text))


def _pools(articles, toks):
    """The names (proper nouns, capitalised in at least 95% of their uses, one token in both tokenizers) and
    the lower-case words (one token in both), each seen at least five times."""
    counts = collections.Counter()
    for a in articles:
        counts.update(re.findall(r"[A-Za-z]+", a))
    proper, lower = [], []
    for w, c in counts.items():
        if not w.isascii():
            continue
        if len(w) >= 3 and w[0].isupper() and w[1:].islower() and c >= 5 and w not in EXCLUDE:
            if c / (c + counts.get(w.lower(), 0)) >= 0.95:
                if all(_one_token(t, w) is not None for t in toks.values()):
                    proper.append(w)
        elif len(w) >= 4 and w.islower() and c >= 5:
            if all(_one_token(t, w) is not None for t in toks.values()):
                lower.append(w)
    return sorted(proper), sorted(lower)


def _positions(ids, token):
    """The positions of a token."""
    return [i for i, t in enumerate(ids) if t == token]


def _edit(text, word, new, which=None):
    """Every whole-word occurrence of word replaced by new, or only occurrence number `which`."""
    pattern = re.compile(r"(?<![A-Za-z])" + re.escape(word) + r"(?![A-Za-z])")
    if which is None:
        return pattern.sub(new, text)
    start, end = [m.span() for m in pattern.finditer(text)][which]
    return text[:start] + new + text[end:]


def build_contexts():
    """The contexts, with the texts of the cause and the controls and, per tokenizer, the token ids, the
    mentions' positions and the query sites; cached as contexts.json."""
    from transformers import AutoTokenizer

    toks = {k: AutoTokenizer.from_pretrained(v) for k, v in TOKENIZERS.items()}
    articles = _corpus()
    proper, lower = _pools(articles, toks)
    rng = np.random.default_rng(0)
    candidates = []
    for ai, article in enumerate(articles):
        ids_all = toks["pythia"](article, add_special_tokens=False).input_ids
        for w in range(min(MAX_WINDOWS, len(ids_all) // WINDOW)):
            text = toks["pythia"].decode(ids_all[w * WINDOW:(w + 1) * WINDOW])
            ids = {k: t(text, add_special_tokens=False).input_ids for k, t in toks.items()}
            names = []
            for word in set(re.findall(r"[A-Z][a-z]+", text)) & set(proper):
                n = _count(text, word)
                if n >= 3 and all(len(_positions(ids[k], _one_token(toks[k], word))) == n for k in toks):
                    names.append((n, word))
            if not names:
                continue
            most = max(n for n, _ in names)
            word = sorted(w_ for n, w_ in names if n == most)[rng.integers(sum(n == most for n, _ in names))]
            candidates.append(dict(article=ai, window=w, text=text, entity=word, n_mentions=most))
    out = []
    for ci in rng.permutation(len(candidates)):
        record = _context(candidates[ci], toks, proper, lower)
        if record is not None:
            out.append(record)
        if len(out) >= N_CONTEXTS:
            break
    with open(os.path.join(folder(), "contexts.json"), "w") as f:
        json.dump(out, f)
    return out


def _context(c, toks, proper, lower):
    """One context with its rename (to a name absent from it), its controls and its tokens; None where a
    tokenizer does not keep the edits token for token."""
    rng = np.random.default_rng([1, int(c["article"]), int(c["window"])])
    text, name = c["text"], c["entity"]
    present = set(re.findall(r"[A-Za-z]+", text))
    new = str(rng.choice([w for w in proper if w not in present]))
    n = c["n_mentions"]
    record = dict(article=c["article"], window=c["window"], entity=name, rename_to=new,
                  texts=dict(orig=text, rename=_edit(text, name, new),
                             one=_edit(text, name, new, which=n - 2)),
                  tok={})
    pythia_ids = toks["pythia"](text, add_special_tokens=False).input_ids
    mentions = _positions(pythia_ids, _one_token(toks["pythia"], name))
    unrelated = []
    for i in range(1, mentions[2]):
        word = toks["pythia"].decode([pythia_ids[i]])
        if word.startswith(" ") and word[1:] in lower and _count(text, word[1:]) == 1 \
                and all(abs(i - m) > 1 for m in mentions):
            unrelated.append(word[1:])
    if not unrelated:
        return None
    word = str(rng.choice(unrelated))
    replacement = str(rng.choice([w for w in lower if w not in present]))
    record["unrelated"], record["unrelated_to"] = word, replacement
    record["texts"]["unrel"] = _edit(text, word, replacement)
    for k, t in toks.items():
        ids = {key: t(s, add_special_tokens=False).input_ids for key, s in record["texts"].items()}
        length = len(ids["orig"])
        if any(len(v) != length for v in ids.values()):
            return None
        a, b = _one_token(t, name), _one_token(t, new)
        positions = _positions(ids["orig"], a)
        one = list(ids["orig"])
        one[positions[n - 2]] = b
        unrelated_at = _positions(ids["orig"], _one_token(t, word))
        if ids["rename"] != [b if x == a else x for x in ids["orig"]] or ids["one"] != one \
                or len(unrelated_at) != 1:
            return None
        if [i for i in range(length) if ids["unrel"][i] != ids["orig"][i]] != unrelated_at:
            return None
        record["tok"][k] = dict(ids=ids, mentions=positions, sites=positions[2:][-MAX_SITES:],
                                last_site=positions[-1], one_pos=positions[n - 2], unrel_pos=unrelated_at[0])
    return record


def contexts():
    """The cached contexts."""
    with open(os.path.join(folder(), "contexts.json")) as f:
        return json.load(f)


# ------------------------------------------------------------------ the measurement

def load_model(model_key, rev):
    """A pretrained model in float32 with eager attention (so that attention is returned), and its
    tokenizer."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = MODELS[model_key]
    tok = AutoTokenizer.from_pretrained(name)
    kwargs = dict(dtype=torch.float32, attn_implementation="eager")
    if rev != "main":
        kwargs["revision"] = rev
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tok


class Values:
    """Hooks recording every layer's values (B, H, T, dh) and heads' outputs before the output map; and each
    head's value map W (H, dh, d) on its normalised input."""

    def __init__(self, model):
        self.model, self.v, self.o, self.hooks = model, {}, {}, []
        config = model.config
        self.neox = hasattr(model, "gpt_neox")
        self.H = config.num_attention_heads
        self.dh = config.hidden_size // self.H if self.neox else model.model.layers[0].self_attn.head_dim
        self.layers = model.gpt_neox.layers if self.neox else model.model.layers
        self.W = []
        for layer in self.layers:
            if self.neox:
                w = layer.attention.query_key_value.weight  # (3d, d), per head [q, k, v] blocks of dh
                w = w.view(self.H, 3 * self.dh, -1)[:, 2 * self.dh:]
            else:
                n_kv = config.num_key_value_heads
                w = layer.self_attn.v_proj.weight.view(n_kv, self.dh, -1).repeat_interleave(self.H // n_kv, 0)
            self.W.append(w.detach().double())

    def metric(self):
        """M = (W Wᵀ)⁻¹ per layer and head, so that ‖P_E y‖² = Δvᵀ M Δv for E the row space of W."""
        out = []
        for w in self.W:
            G = w @ w.transpose(1, 2)
            G = G + RIDGE * G.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(G.shape[-1],
                                                                                          dtype=G.dtype)
            out.append(torch.linalg.inv(G))
        return torch.stack(out)  # (L, H, dh, dh)

    def __enter__(self):
        for li, layer in enumerate(self.layers):
            if self.neox:
                def hook(mod, args, out, li=li):
                    B, T, _ = out.shape
                    qkv = out.view(B, T, self.H, 3 * self.dh).transpose(1, 2)
                    self.v[li] = qkv[..., 2 * self.dh:].detach()
                self.hooks.append(layer.attention.query_key_value.register_forward_hook(hook))
                output_map = layer.attention.dense
            else:
                n_kv = self.model.config.num_key_value_heads

                def hook(mod, args, out, li=li, n_kv=n_kv):
                    B, T, _ = out.shape
                    v = out.view(B, T, n_kv, self.dh).transpose(1, 2)
                    self.v[li] = v.repeat_interleave(self.H // n_kv, 1).detach()
                self.hooks.append(layer.self_attn.v_proj.register_forward_hook(hook))
                output_map = layer.self_attn.o_proj

            def pre(mod, args, li=li):
                self.o[li] = args[0].detach()
            self.hooks.append(output_map.register_forward_pre_hook(pre))
        return self

    def __exit__(self, *exc):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []


def forward(model, cap, ids):
    """Attention (L, H, T, T) and values (L, H, T, dh), float64, for one sequence."""
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False, output_attentions=True)
    att = torch.stack([a[0] for a in out.attentions]).double()
    V = torch.stack([cap.v[l][0] for l in range(len(out.attentions))]).double()
    return att, V


def held_value(att, V, q, j):
    """Each head's held value at query q without token j (the centre of its frame for its logit on j), the
    value at j, (L, H, dh) each, and the attention a_j."""
    a = att[:, :, q, :]  # (L, H, T)
    o = torch.einsum("lht,lhtd->lhd", a, V)
    aj, vj = a[:, :, j], V[:, :, j]
    return (o - aj[..., None] * vj) / (1 - aj[..., None]).clamp_min(1e-12), vj, aj


def _quadratic(M, x):
    """xᵀ M x per layer and head; x (L, H, dh)."""
    return torch.einsum("lhd,lhde,lhe->lh", x, M, x)


def kappa_terms(M, before, after, q, j, floor=False):
    """For token j: the numerator and denominator of κ in the input metric and in the Euclidean one, zero
    where the head lacks leverage on j (floor=True: also where a_j < A_MIN). before, after: (att, V) of the
    sequence and of its replay with the cause changed."""
    c0, v0, aj = held_value(*before, q, j)
    c1, v1, _ = held_value(*after, q, j)
    R, E = v1 - v0, c1 - c0
    ok = ((1 - aj) >= LEV_MIN).double()
    if floor:
        ok = ok * (aj >= A_MIN).double()
    D = E - R
    return _quadratic(M, D) * ok, _quadratic(M, R) * ok, (D * D).sum(-1) * ok, (R * R).sum(-1) * ok


def head_types(model, tok, cap, n=40, B=16):
    """Previous-token, prefix-matching and duplicate-token scores per (layer, head), on random one-token words
    repeated once after the prefix 'Words:' (as pythia.py's prefix scores)."""
    pool = []
    for i in range(min(tok.vocab_size, 151643)):
        w = tok.decode([i])
        if 5 <= len(w) <= 10 and w[0] == " " and w[1:].isalpha() and w[1:].islower() and w[1:].isascii():
            if tok(w, add_special_tokens=False).input_ids == [i]:
                pool.append(i)
    rng = np.random.default_rng(11)
    prefix = tok("Words:", add_special_tokens=False).input_ids
    P = len(prefix)
    previous, prefix_matching, duplicate = 0, 0, 0
    for _ in range(B):
        words = list(np.array(pool)[rng.choice(len(pool), n, replace=False)])
        att, _ = forward(model, cap, [int(x) for x in prefix + words + words])
        second = np.arange(P + n, P + 2 * n - 1)
        after = np.arange(P + 1, P + 2 * n)
        prefix_matching = prefix_matching + att[:, :, second, second - n + 1].mean(-1)
        duplicate = duplicate + att[:, :, second, second - n].mean(-1)
        previous = previous + att[:, :, after, after - 1].mean(-1)
    return (previous / B).numpy(), (prefix_matching / B).numpy(), (duplicate / B).numpy()


def measure(model_key, rev, n_contexts=None, path=None):
    """Every head of one model at every site of the contexts (the first n_contexts, if given); the arrays of
    the module docstring, saved at `path` (default: the cache) and returned."""
    model, tok = load_model(model_key, rev)
    tk = "qwen" if model_key == "qwen" else "pythia"
    items = contexts()[:n_contexts]
    names = ("cls", "mass", "sink", "num", "den", "num_e", "den_e", "nq", "dq", "nn", "dn", "nu", "du", "ns",
             "ds", "nsr", "dsr", "aj_new", "ctx", "q", "nitems", "nf", "df", "self")
    rows = {k: [] for k in names}
    t0 = time.time()
    with Values(model) as cap:
        M = cap.metric()
        check = None
        for ci, c in enumerate(items):
            t = c["tok"][tk]
            runs = {k: forward(model, cap, t["ids"][k]) for k in ("orig", "rename", "unrel", "one")}
            if ci == 0:
                att, V = forward(model, cap, t["ids"]["orig"])
                o = torch.einsum("lhst,lhtd->lhsd", att, V)
                L, H, T, dh = o.shape
                ref = torch.stack([cap.o[l][0].view(T, H, dh).transpose(0, 1) for l in range(L)]).double()
                check = float((o - ref).abs().max() / ref.abs().max())
            _site_rows(rows, M, runs, t, ci)
        previous, prefix_matching, duplicate = head_types(model, tok, cap)
    out = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v) for k, v in rows.items()}
    out.update(prev=previous, prefix=prefix_matching, dup=duplicate, check=np.array(check))
    path = path or result_path(model_key, rev)
    np.savez_compressed(path, **out)
    print(f"{model_key} {rev}: {len(out['ctx'])} sites in {time.time() - t0:.0f} s; output check {check:.1e}")
    return out


def _site_rows(rows, M, runs, t, ci):
    """Append one context's sites to rows."""
    before = runs["orig"]
    att0 = before[0]
    for q in t["sites"]:
        items = [m for m in t["mentions"] if m < q]
        a = att0[:, :, q, :]
        shape = a.shape[:2]
        on_items = a[:, :, items].numpy()
        rows["cls"].append(np.array([[CLASSES.index(frames.site_class(on_items[l, h]))
                                      for h in range(shape[1])] for l in range(shape[0])]))
        rows["mass"].append(on_items.sum(-1))
        rows["sink"].append(a[:, :, 0].numpy())
        rows["aj_new"].append(a[:, :, items[-1]].numpy())
        rows["self"].append(a[:, :, q].numpy())
        totals = [torch.zeros(shape, dtype=torch.float64) for _ in range(6)]
        for j in items:
            for k, term in enumerate(kappa_terms(M, before, runs["rename"], q, j)):
                totals[k] += term
            floored = kappa_terms(M, before, runs["rename"], q, j, floor=True)
            totals[4] += floored[0]
            totals[5] += floored[1]
        for k, name in enumerate(("num", "den", "num_e", "den_e", "nf", "df")):
            rows[name].append(totals[k].numpy())
        for (num, den), (run, j) in zip((("nq", "dq"), ("nn", "dn"), ("nu", "du")),
                                        ((runs["rename"], q), (runs["rename"], items[-1]),
                                         (runs["unrel"], t["unrel_pos"]))):
            n_, d_, _, _ = kappa_terms(M, before, run, q, j)
            rows[num].append(n_.numpy())
            rows[den].append(d_.numpy())
        if q == t["last_site"]:
            ns, ds, _, _ = kappa_terms(M, before, runs["one"], q, t["one_pos"])
            nsr, dsr, _, _ = kappa_terms(M, before, runs["rename"], q, t["one_pos"])
            values = [x.numpy() for x in (ns, ds, nsr, dsr)]
        else:
            values = [np.full(shape, np.nan)] * 4
        for name, x in zip(("ns", "ds", "nsr", "dsr"), values):
            rows[name].append(x)
        rows["ctx"].append(ci)
        rows["q"].append(q)
        rows["nitems"].append(len(items))
