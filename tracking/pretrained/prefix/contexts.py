"""k12: the passages (specification: runs/k12_spec.md in the cache).

natural: WikiText-103 windows of 256 Pythia tokens with a clean repeated bigram P C (both single capitalised word
tokens in both tokenizers; P at least three times, every occurrence followed by C).
templated: WikiText-2 passages with four inserted sentences naming "Mr X" / "Mrs X" / "Dr X".

For each passage and tokenizer: ids of the original, of the consistent rename C -> C', of the rename of the newest
earlier continuation only and of the oldest only (both at the last site); the positions of P, the sites, the items.

Run: python -m tracking.pretrained.prefix.contexts   (from the release folder); writes runs/contexts_{natural,templated}.json.
"""

import json
import re

from ._store import out_path
import numpy as np
from ..names import TOKENIZERS, _one_token, _pools

from . import corpus

WINDOW = 256
MAX_WINDOWS = 3
N_NATURAL = 300
N_TEMPLATED = 150
MAX_SITES = 6
TITLES = ("Mr", "Mrs", "Dr")
TEMPLATES = ("{P} {X} said that the work would continue.", "According to {P} {X}, the decision was final.",
             "This view was shared by {P} {X}.", "{P} {X} later described it as a turning point.",
             "In a letter, {P} {X} wrote that the result was welcome.", "The plan was opposed by {P} {X} at first.",
             "{P} {X} was not available for comment.", "{P} {X} returned to the subject the following year.",
             "Critics, including {P} {X}, questioned the account.", "It was {P} {X} who first raised the matter.",
             "{P} {X} added that further changes were likely.", "Speaking later, {P} {X} disagreed.")
CAP = re.compile(r"^ [A-Z][a-z]+$")


def tokenizers():
    from transformers import AutoTokenizer
    return {k: AutoTokenizer.from_pretrained(v) for k, v in TOKENIZERS.items()}


def _word(text, w):
    return re.compile(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])")


def _record(text, P, C, new, toks, kind, extra):
    """The record of one passage, or None where a tokenizer does not keep P, C, C' single tokens or the rename
    token for token, or where P is not always followed by C."""
    rename_text = _word(text, C).sub(new, text)
    rec = dict(kind=kind, prefix=P, cont=C, rename_to=new, text=text, tok={}, **extra)
    for k, t in toks.items():
        p, c, c2 = _one_token(t, P), _one_token(t, C), _one_token(t, new)
        if None in (p, c, c2):
            return None
        ids = t(text, add_special_tokens=False).input_ids
        ren = t(rename_text, add_special_tokens=False).input_ids
        if ren != [c2 if x == c else x for x in ids]:
            return None
        occ = [i for i, x in enumerate(ids) if x == p]
        if len(occ) < 3 or occ[-1] + 1 >= len(ids) or any(ids[i + 1] != c for i in occ):
            return None
        sites = occ[2:][-MAX_SITES:]
        last = occ[-1]
        earlier = [i + 1 for i in occ if i < last]  # the last site's items
        new_only, old_only = list(ids), list(ids)
        new_only[earlier[-1]] = c2
        old_only[earlier[0]] = c2
        rec["tok"][k] = dict(ids=dict(orig=ids, rename=ren, new_only=new_only, old_only=old_only), prefix_pos=occ,
                             sites=sites, last_site=last, p=p, c=c, c2=c2,
                             cont_pos=[i for i, x in enumerate(ids) if x == c])
    return rec


def natural(toks, proper):
    articles = corpus.articles("wikitext-103-raw-v1", splits=("train",))
    tp = toks["pythia"]
    rng = np.random.default_rng(0)
    capids = {i for i in range(tp.vocab_size) if CAP.match(tp.decode([i]))}
    pool = sorted(proper)
    out = []
    for ai in rng.permutation(len(articles)):
        ids_all = tp(articles[ai], add_special_tokens=False).input_ids
        for w in range(min(MAX_WINDOWS, len(ids_all) // WINDOW)):
            win = ids_all[w * WINDOW:(w + 1) * WINDOW]
            cands = sorted({(win[i], win[i + 1]) for i in range(WINDOW - 1)
                            if win[i] in capids and win[i + 1] in capids})
            good = [(p, c) for p, c in cands
                    if win.count(p) >= 3 and all(win[i + 1] == c for i in range(WINDOW - 1) if win[i] == p)
                    and win[-1] != p]
            if not good:
                continue
            p, c = good[int(rng.integers(len(good)))]
            text = tp.decode(win)
            P, C = tp.decode([p])[1:], tp.decode([c])[1:]
            present = set(re.findall(r"[A-Za-z]+", text))
            new = str(rng.choice([x for x in pool if x not in present]))
            rec = _record(text, P, C, new, toks, "natural", dict(article=int(ai), window=w))
            if rec is not None:
                out.append(rec)
            break  # one window per article, so passages are independent
        if len(out) >= N_NATURAL:
            break
    return out


def templated(toks, proper):
    articles = corpus.articles()
    tp = toks["pythia"]
    rng = np.random.default_rng(1)
    pool = sorted(proper)
    out = []
    for ai in rng.permutation(len(articles)):
        text = articles[ai]
        if any(_word(text, t).search(text) for t in TITLES + ("Ms", "Miss")):
            continue
        ids = tp(text, add_special_tokens=False).input_ids
        if len(ids) < 200:
            continue
        base = tp.decode(ids[:170])
        sentences = re.split(r"(?<=[.!?])\s+", base.strip())[:-1]  # drop the cut sentence
        if len(sentences) < 6:
            continue
        P = TITLES[len(out) % 3]
        present = set(re.findall(r"[A-Za-z]+", base))
        X, new = [str(x) for x in rng.choice([x for x in pool if x not in present], 2, replace=False)]
        slots = sorted(rng.choice(np.arange(1, len(sentences) + 1), 4, replace=False))
        temps = rng.choice(len(TEMPLATES), 4, replace=False)
        parts = []
        for i, s in enumerate(sentences):
            parts.append(s)
            for slot, tmp in zip(slots, temps):
                if slot == i + 1:
                    parts.append(TEMPLATES[tmp].format(P=P, X=X))
        if not parts[0][0].isalpha():
            continue
        text = " ".join(parts)
        if _word(text, X).search(text) is None or len(_word(text, X).findall(text)) != 4:
            continue
        rec = _record(text, P, X, new, toks, "templated", dict(article=int(ai)))
        if rec is not None and all(len(v["prefix_pos"]) == 4 for v in rec["tok"].values()):
            out.append(rec)
        if len(out) >= N_TEMPLATED:
            break
    return out


def main():
    toks = tokenizers()
    proper, _ = _pools(corpus.articles(), toks)
    for name, fn in (("templated", templated), ("natural", natural)):
        recs = fn(toks, proper)
        with open(out_path(f"contexts_{name}.json"), "w") as f:
            json.dump(recs, f)
        n_sites = {k: sum(len(r["tok"][k]["sites"]) for r in recs) for k in toks}
        print(name, len(recs), "passages; sites", n_sites)


if __name__ == "__main__":
    main()
