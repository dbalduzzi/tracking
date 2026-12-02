"""k13 Part 3: Lookback Lens features (Chuang et al. 2024), the lookback ratio per layer and head,
LR = A(context) / (A(context) + A(new)), A the mean attention on the context's tokens and on the response's tokens
so far. Adapted (spec): the response begins at the token 'Answer' (on the hand-built set the answer's opening counts
as response), the context is every token before it. Saved per item: 'span' (the steps that predict the answer's
tokens; hand-built: the last position) and 'all' (every response step), each (layers, heads).

Hand-built set: gain.py's items, rebuilt (checked text for text against the measured items), for whichever model
gain.G has loaded. NQ-Swap: nqswap.py's items (the model's own greedy answers).
"""

import numpy as np
import torch

BATCH = 16


def _answer_pos(tok, ids):
    """The index of the last token 'Answer' in ids."""
    pos = [i for i, t in enumerate(ids) if tok.decode([t]).strip() == "Answer"]
    assert pos, tok.decode(ids)
    return pos[-1]


@torch.no_grad()
def ratios(model, tok, rows, spans, a0s, pad_id=0, batch=BATCH):
    """rows: token id lists; spans: per row the query positions of the span; a0s: the response's first position.
    Returns arrays (B, L, H) for the span and for every response step."""
    out_span, out_all = [], []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        B, T = len(chunk), max(map(len, chunk))
        X = torch.full((B, T), pad_id, dtype=torch.long)
        M = torch.zeros(B, T, dtype=torch.long)
        for b, r in enumerate(chunk):
            X[b, :len(r)] = torch.tensor(r)
            M[b, :len(r)] = 1
        o = model.model(input_ids=X, attention_mask=M, output_attentions=True)
        A = torch.stack(o.attentions, 1)  # (B, L, H, T, T)
        for b, r in enumerate(chunk):
            a0, n = a0s[i + b], len(r)
            steps = list(range(a0, n))  # every response step (query positions from 'Answer' on)
            lr = {}
            for p in steps:
                ctx = A[b, :, :, p, :a0].mean(-1)
                new = A[b, :, :, p, a0:p + 1].mean(-1)
                lr[p] = (ctx / (ctx + new).clamp_min(1e-30)).numpy()
            out_span.append(np.mean([lr[p] for p in spans[i + b]], 0))
            out_all.append(np.mean([lr[p] for p in steps], 0))
    return np.array(out_span), np.array(out_all)


def handbuilt(G, rel, seed, measured):
    """Lookback features of gain.py's items for (rel, seed); `measured` is the run_one result (for the check)."""
    L = G.lm()
    tok, model = L["tok"], L["m"]
    facts, vals, keep = G.known(rel)
    items = G.make_items(rel, seed, facts, vals, keep)
    assert [it["text"] for it in items] == [m["text"] for m in measured["items"]], "items differ"
    prefix = tok(G.open_prefix(G.RELATIONS[rel])).input_ids
    rows, spans, a0s = [], [], []
    for it in items:
        r = prefix + it["ids"]
        rows.append(r)
        a0s.append(_answer_pos(tok, r))
        spans.append([len(r) - 1])
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    return ratios(model, tok, rows, spans, a0s, pad)


def nqswap(N, items, n_demo):
    """Lookback features for NQ-Swap items with their answers (ans_ids)."""
    L = N.lm()
    tok, model = L["tok"], L["m"]
    rows, spans, a0s = [], [], []
    for it in items:
        P = N.ids(N.prompt(it["ctx"], it["q"], n_demo))
        r = P + list(it["ans_ids"])
        rows.append(r)
        a0s.append(_answer_pos(tok, P))
        spans.append(list(range(len(P) - 1, len(r) - 1)))
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    return ratios(model, tok, rows, spans, a0s, pad, batch=2)
