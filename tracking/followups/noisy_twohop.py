"""Follow-up to Experiment 6 (code exp8; in the paper, §6.4, "Weighing, and understanding"): two-hop questions
about repeated, noisy statements.

Question. In Experiment 6 the hop heads select: each statement appears once, the second hop head attends to
it almost entirely, and the explanation is held in the answer, not understood (Definition 4). Experiment 1
says heads weigh when the evidence about one quantity is repeated and noisy, and that the centres of heads
that weigh come to track. Prediction: when every statement appears k times, each copy's object replaced with
probability p by an entity drawn uniformly from the episode's eight (it may be the true one), so that the best
estimate of f(B) pools the copies, the second hop head comes to weigh B's copies, and its centre, measured
through the value map (κ_E, as induction/valuespace.py), tracks the intermediate moved alone:
κ(P_E ∂_m x M_u e, P_E ∂_m x̂ M_u e), understanding in the sense of Definition 4.

Data (as twohop/data.py, generalised). Eight entities, f a random function without fixed points (twohop/data's
'func', its recombination structures; a single cycle, Experiment 6's training prior, makes the exact Bayes
answer nearly always right from the bijection constraint over all 8k copies, which no pooling head can use;
under 'func' the statements are independent, so the Bayes estimate of f(B) pools B's copies); the context lists k copies
of "x, object, SEP" for every entity x, all 8k shuffled together; then four questions "Q_k, A, f^k(A)", k one
or two, about distinct entities, the loss on the answers only, the answers from the latent f. Context length
8·3k + 12. Training as Experiment 6: AdamW 1e-3, 200 warm-up steps, weight decay 0.01, batches of 64, clipped
at 1; checkpoints at CKPTS.

Measurement (200 two-hop items "context, Q2, A", the answer predicted at A, one item per context):
  interventions, replayed with every copy's position and corruption draw kept:
    (b) the intermediate alone: f(B) = C becomes C'' ∉ {A, B, C}, so every uncorrupted copy of B's statement
        now says C''; the chain's answer is C'' (for the cycle baseline, by swapping f(B) and f(D),
        D = f^-1(C''), as Experiment 6 does, which keeps every entity's count);
    (a) the cause: f(A) = B becomes B' ∉ {A, B} with f(B') ≠ C; chain answer f(B') (cycles: by a swap).
  network: two-hop accuracy; how often the answer follows (b) and (a); against two optima: the Bayes
    answer under the training prior (for 'func', statement by statement, which pools each statement's
    copies; for cycles, over all 5,040 cycles) and the majority chain (the mode of A's copies, then of that
    entity's copies; ties shared).
  per head (l, h), at the question q:
    attention to A's copies' objects (hop-1 score, summed) and to B's (hop-2 score); weigh or select by
      the paper's rule (frames.site_class) with B's copies as the items, and with A's;
    κ_E of its centre for the intermediate moved alone (b): for each copy τ of B's statement, the weight
      is the logit q → τ, the input the head's layer-normalised input u_τ, E the row space of W_V; the
      centre's response is P_E(Σ_{k≠τ} ã_k u_k)(after) − (before), ã renormalised without τ; the input's
      response is the generative model's, ∂_m x = (1 − p)(ū_C'' − ū_C), ū_c the mean input at statement
      objects carrying c ('E'), or (1 − p)(u_τ(C'') − u_τ(C)) from replays of τ's own token in the
      unchanged sequence ('T'); pooled over items and copies, κ_E = 1 − Σ‖dE − P_E R‖²/Σ‖P_E R‖², coverage
      Σ‖P_E R‖²/Σ‖R‖²; 'Ew' the same without sites where a_τ > 0.999 (no held value); 'V' the comparison
      after W_V; 'dec' the held value decoded from attention over entity tokens (without τ) against
      (1 − p)(e_C'' − e_C);
    the same κ_E for the cause (a) with A's copies as τ ('Ea'): the first hop head's centre tracking B.
Baseline: the released Experiment 6 chain networks (exp8/models, read only) measured by the same code with
k = 1, p = 0. Controls: every network untrained (step 0).

Cached under followup/noisy_twohop/ (train, measure, baseline). Run from the release folder:
  TRACKING_CACHE=../tracking_cache OMP_NUM_THREADS=1 python -m tracking.followups.noisy_twohop pilot|full|report
"""

import itertools
import sys
import time

import numpy as np
import torch

from .. import frames, settings
from ..transformer import Transformer
from ..twohop import data as D8
from ..twohop import train as T8

N_ENT, SEP = D8.N_ENT, D8.SEP
QTOK = {1: D8.Q1, 2: D8.Q2}
VOCAB, N, NQ = D8.VOCAB, D8.N, D8.NQ
PREFIX = "followup/noisy_twohop"
CKPTS = (0, 250, 500, 1000, 2000, 3000, 4000, 6000, 8000, 10000, 14000, 20000, 26000, 32000, 40000, 50000,
         60000, 70000, 80000)
BATCH, LR = 64, 1e-3
NI = 200
WHOLLY = 0.999


# ------------------------------------------------------------------ data

def seq_len(k):
    """Training sequence length: 8k statements of three tokens and four questions of three."""
    return N * k * 3 + NQ * 3


def draw_noise(rng, ents, k, p):
    """Per entity and copy: None (the copy states f(x)) or the entity it is corrupted to."""
    return {x: [int(rng.choice(ents)) if rng.random() < p else None for _ in range(k)] for x in ents}


def render(f, ents, order, noise):
    """The context's tokens and, per entity, its copies' object positions (in copy order)."""
    k = len(noise[ents[0]])
    blocks = [(x, i) for x in ents for i in range(k)]
    toks, objs = [], {x: [None] * k for x in ents}
    for bi in order:
        x, i = blocks[bi]
        objs[x][i] = len(toks) + 1
        toks += [x, f[x] if noise[x][i] is None else noise[x][i], SEP]
    return toks, objs


def observed(f, ents, noise):
    """Each entity's copies' objects."""
    return {x: [f[x] if o is None else o for o in noise[x]] for x in ents}


PRIOR = "func"  # the trained networks' mapping prior


def episode(k, p, rng):
    """One training episode: tokens and the positions whose next token is an answer."""
    ents, f = D8.mapping(rng, PRIOR)
    noise = draw_noise(rng, ents, k, p)
    toks, _ = render(f, ents, rng.permutation(N * k), noise)
    answer_at = []
    for a in rng.choice(ents, NQ, replace=False):
        hops = int(rng.choice((1, 2)))
        answer_at.append(len(toks) + 1)
        toks += [QTOK[hops], int(a), D8.hop(f, int(a), hops)]
    return toks, answer_at


def batch(k, p, rng, B):
    """B training episodes (B, T) and the mask of positions whose next token is an answer."""
    T = seq_len(k)
    X = np.full((B, T), SEP, dtype=np.int64)
    mask = np.zeros((B, T), dtype=bool)
    for b in range(B):
        toks, at = episode(k, p, rng)
        X[b, :len(toks)] = toks
        mask[b, at] = True
    return X, mask


# ------------------------------------------------------------------ training

def tag(k, p, arch, L, seed, steps):
    """A network's name."""
    return f"{PRIOR}_k{k}_p{p}_{arch}{L}_s{seed}_n{steps}"


def ckpts(steps):
    """The checkpoints of a run of `steps` updates."""
    return tuple(c for c in CKPTS if c < steps) + (steps,)


def model_path(k, p, arch, L, seed, steps, step):
    """Where a checkpoint is saved."""
    return settings.path(PREFIX, "models", f"{tag(k, p, arch, L, seed, steps)}_{step}.pt")


def new_model(k, arch, L):
    """An untrained network of the kind."""
    return Transformer(VOCAB, seq_len(k), n_layers=L, mlp=(arch == "mlp"))


def load(k, p, arch, L, seed, steps, step):
    """A checkpoint, in evaluation mode, without gradients."""
    model = new_model(k, arch, L)
    model.load_state_dict(torch.load(model_path(k, p, arch, L, seed, steps, step), weights_only=True))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


def _evalset(k, p, n=512):
    """Held-out episodes: tokens and (episode, position, hops, answer)."""
    rng = np.random.default_rng([999, k, int(round(100 * p))])
    X = np.full((n, seq_len(k)), SEP, dtype=np.int64)
    rows = []
    for b in range(n):
        toks, at = episode(k, p, rng)
        X[b, :len(toks)] = toks
        for pos in at:
            rows.append((b, pos, 1 if toks[pos - 1] == QTOK[1] else 2, toks[pos + 1]))
    return torch.as_tensor(X), rows


def train(k, p, arch, L, seed, steps):
    """Train one network as Experiment 6 does, saving its checkpoints; returns its history."""
    torch.manual_seed(seed)
    rng = np.random.default_rng([seed, k, int(round(100 * p)), L, 11])
    Xe, rows = _evalset(k, p)
    model = new_model(k, arch, L)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    hist, t0 = [], time.time()
    saves = ckpts(steps)
    for it in range(steps + 1):
        if it in saves:
            torch.save(model.state_dict(), model_path(k, p, arch, L, seed, steps, it))
        if it % 500 == 0 or it == steps:
            model.eval()
            hist.append(dict(T8.evaluate(model, Xe, rows), step=it, seconds=time.time() - t0))
            model.train()
        if it == steps:
            break
        X, mask = batch(k, p, rng, BATCH)
        X, mask = torch.as_tensor(X), torch.as_tensor(mask)
        for group in opt.param_groups:
            group["lr"] = LR * min(1.0, (it + 1) / 200)
        logprobs = model(X)[:, :-1].log_softmax(-1)
        nll = -logprobs.gather(-1, X[:, 1:, None])[..., 0]
        m = mask[:, :-1].float()
        loss = (nll * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return settings.round_floats(dict(k=k, p=p, arch=arch, L=L, seed=seed, steps=steps, hist=hist,
                                      seconds=time.time() - t0))


def train_more(k, p, arch, L, seed, steps_from, steps):
    """Continue a finished run of `steps_from` updates to `steps` (fresh AdamW, the same warm-up, a fresh
    data stream), saving its checkpoints under the longer run's name (the earlier ones re-saved there)."""
    first = settings.load(PREFIX + "/train", k, p, arch, L, seed, steps_from)
    for st in ckpts(steps_from):
        torch.save(torch.load(model_path(k, p, arch, L, seed, steps_from, st), weights_only=True),
                   model_path(k, p, arch, L, seed, steps, st))
    torch.manual_seed(seed + 1000)
    rng = np.random.default_rng([seed, k, int(round(100 * p)), L, 11, steps_from])
    Xe, rows = _evalset(k, p)
    model = load(k, p, arch, L, seed, steps_from, steps_from)
    for param in model.parameters():
        param.requires_grad_(True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    hist, t0 = list(first["hist"]), time.time()
    saves = [c for c in ckpts(steps) if c > steps_from]
    for it in range(steps_from, steps + 1):
        if it in saves:
            torch.save(model.state_dict(), model_path(k, p, arch, L, seed, steps, it))
        if it > steps_from and (it % 500 == 0 or it == steps):
            model.eval()
            hist.append(dict(T8.evaluate(model, Xe, rows), step=it, seconds=time.time() - t0))
            model.train()
        if it == steps:
            break
        X, mask = batch(k, p, rng, BATCH)
        X, mask = torch.as_tensor(X), torch.as_tensor(mask)
        for group in opt.param_groups:
            group["lr"] = LR * min(1.0, (it - steps_from + 1) / 200)
        logprobs = model(X)[:, :-1].log_softmax(-1)
        nll = -logprobs.gather(-1, X[:, 1:, None])[..., 0]
        m = mask[:, :-1].float()
        loss = (nll * m).sum() / m.sum()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return settings.round_floats(dict(k=k, p=p, arch=arch, L=L, seed=seed, steps=steps, steps_from=steps_from,
                                      hist=hist, seconds=first["seconds"] + time.time() - t0))


# ------------------------------------------------------------------ the optima

_CYCLES = None


def cycles():
    """Every single cycle on N indices, as an (N-1)! × N array σ (σ[i] the image of i)."""
    global _CYCLES
    if _CYCLES is None:
        rows = []
        for perm in itertools.permutations(range(1, N)):
            order = (0,) + perm
            s = np.empty(N, dtype=np.int64)
            for i in range(N):
                s[order[i]] = order[(i + 1) % N]
            rows.append(s)
        _CYCLES = np.stack(rows)
    return _CYCLES


def bayes_two_hop(obs, ents, A, p, kind):
    """P(f(f(A)) = c) over the entities under the prior `kind`, given every copy's object."""
    if kind == "func":
        return _bayes_func(obs, ents, A, p)
    index = {e: i for i, e in enumerate(ents)}
    M = np.zeros((N, N))
    for x, objects in obs.items():
        for o in objects:
            M[index[x], index[o]] += 1
    sig = cycles()
    score = M[np.arange(N)[None, :], sig].sum(1)
    if p <= 0:
        w = (score == score.max()).astype(float)
    else:
        lam = np.log((1 - p + p / N) / (p / N))
        w = np.exp(lam * (score - score.max()))
    a = index[A]
    two = sig[np.arange(len(sig)), sig[:, a]]
    post = np.bincount(two, weights=w, minlength=N) / w.sum()
    return {e: float(post[i]) for i, e in enumerate(ents)}


def _bayes_func(obs, ents, A, p):
    """The same under 'func': each f(x) uniform over the other entities, the statements independent."""
    def posterior(x):
        counts = np.array([sum(o == y for o in obs[x]) for y in ents], float)
        allowed = np.array([y != x for y in ents])
        if p <= 0:
            w = (counts == counts[allowed].max()) & allowed
            return w / w.sum()
        lam = np.log((1 - p + p / N) / (p / N))
        w = np.exp(lam * (counts - counts.max())) * allowed
        return w / w.sum()
    first = posterior(A)
    out = np.zeros(N)
    for i, b in enumerate(ents):
        if first[i] > 0:
            out += first[i] * posterior(b)
    return {e: float(out[i]) for i, e in enumerate(ents)}


def _modes(objects):
    """The most frequent objects."""
    values, counts = np.unique(objects, return_counts=True)
    return [int(v) for v in values[counts == counts.max()]]


def majority_two_hop(obs, A):
    """The majority chain's answer distribution: the mode of A's copies, then of that entity's (ties
    shared)."""
    out = {}
    first = _modes(obs[A])
    for b in first:
        second = _modes(obs[b])
        for c in second:
            out[c] = out.get(c, 0.0) + 1.0 / (len(first) * len(second))
    return out


# ------------------------------------------------------------------ measurement items

def items(k, p, n=NI, seed=1234, kind=PRIOR):
    """n two-hop items with the interventions (a) and (b), replayed with every copy's position and
    corruption kept."""
    rng = np.random.default_rng([seed, k, int(round(100 * p)), 0 if kind == "cycle" else 1])
    out = []
    while len(out) < n:
        ents, f = D8.mapping(rng, kind)
        noise = draw_noise(rng, ents, k, p)
        order = rng.permutation(N * k)
        toks, objs = render(f, ents, order, noise)
        A = int(rng.choice(ents))
        B, C = f[A], f[f[A]]
        others = [e for e in ents if e not in (A, B, C)]
        if kind == "cycle":
            inv = {v: u for u, v in f.items()}
            Cpp = int(rng.choice([e for e in others if inv[e] not in (A, B)]))
            fb = dict(f)
            fb[B], fb[inv[Cpp]] = Cpp, C
            Bp = int(rng.choice(others))
            fa = dict(f)
            fa[A], fa[inv[Bp]] = Bp, B
        else:
            if C == A or not others:
                continue  # keep A, B, C distinct, as the cycles do
            Cpp = int(rng.choice(others))
            fb = dict(f)
            fb[B] = Cpp
            choices = [e for e in ents if e not in (A, B) and f[e] != C]
            Bp = int(rng.choice(choices))
            fa = dict(f)
            fa[A] = Bp
        tail = [QTOK[2], A]
        it = dict(seq=toks + tail, seq_b=render(fb, ents, order, noise)[0] + tail,
                  seq_a=render(fa, ents, order, noise)[0] + tail, q=len(toks) + 1, A=A, B=B, C=C,
                  Cpp=Cpp, Bp=Bp, Cp=fa[Bp], objs=objs,
                  corruptB=[o is not None for o in noise[B]], corruptA=[o is not None for o in noise[A]])
        obs, obs_b, obs_a = observed(f, ents, noise), observed(fb, ents, noise), observed(fa, ents, noise)
        it["bayes"] = bayes_two_hop(obs, ents, A, p, kind)
        it["bayes_b"] = bayes_two_hop(obs_b, ents, A, p, kind) if kind == "func" else None
        it["maj"] = majority_two_hop(obs, A)
        it["maj_b"] = majority_two_hop(obs_b, A)
        it["maj_a"] = majority_two_hop(obs_a, A)
        out.append(it)
    return out


def optima(its):
    """The optima's accuracy and how often they follow (b) and (a)."""
    def argmax_hit(dist, target):
        top = max(dist.values())
        best = [c for c, v in dist.items() if v == top]
        return (target in best) / len(best)
    return dict(bayes_acc=float(np.mean([argmax_hit(it["bayes"], it["C"]) for it in its])),
                bayes_follow_b=(float(np.mean([argmax_hit(it["bayes_b"], it["Cpp"]) for it in its]))
                                if its[0]["bayes_b"] is not None else None),
                maj_acc=float(np.mean([it["maj"].get(it["C"], 0.0) for it in its])),
                maj_follow_b=float(np.mean([it["maj_b"].get(it["Cpp"], 0.0) for it in its])),
                maj_follow_a=float(np.mean([it["maj_a"].get(it["Cp"], 0.0) for it in its])))


# ------------------------------------------------------------------ the network

def record(model, X):
    """Logits and, per layer, attention a (B, heads, T, T), values v and the heads' input u (ln1's output)."""
    rec, inputs, hooks = {}, {}, []
    for l, block in enumerate(model.blocks):
        hooks.append(block.ln1.register_forward_hook(lambda m, i, o, l=l: inputs.__setitem__(l, o.detach())))
    with torch.no_grad():
        logits = model(torch.as_tensor(np.asarray(X)), rec=rec)
    for hk in hooks:
        hk.remove()
    for l in rec:
        rec[l]["u"] = inputs[l]
    return logits, rec


def _record_batched(model, X, size=256):
    """record() in batches, concatenated (attention and inputs as numpy)."""
    parts = [record(model, X[s:s + size]) for s in range(0, len(X), size)]
    logits = torch.cat([pt[0] for pt in parts]).numpy()
    rec = {l: dict(a=np.concatenate([pt[1][l]["a"].numpy() for pt in parts]),
                   u=np.concatenate([pt[1][l]["u"].numpy() for pt in parts])) for l in parts[0][1]}
    return logits, rec


def _projector(W):
    """Projector onto the row space of a head's value map W (dh, width)."""
    _, s, Vt = np.linalg.svd(W, full_matrices=False)
    V = Vt[s >= 1e-6 * s[0]]
    return V.T @ V


def _probs(logits, its):
    """Entity probabilities at each item's question."""
    z = np.stack([logits[i, it["q"]] for i, it in enumerate(its)]).astype(np.float64)
    z = np.exp(z - z.max(1, keepdims=True))
    z /= z.sum(1, keepdims=True)
    return z[:, :N_ENT]


def _token_means(rec, its, l, width):
    """ū_c: mean layer-l input at statement objects carrying token c (unchanged contexts)."""
    sums, counts = np.zeros((N_ENT, width)), np.zeros(N_ENT)
    for i, it in enumerate(its):
        for positions in it["objs"].values():
            for pos in positions:
                c = it["seq"][pos]
                sums[c] += rec[l]["u"][i, pos]
                counts[c] += 1
    return sums / np.maximum(counts, 1)[:, None]


def _held(a, u, tau):
    """The head's held input: Σ_{k≠τ} a_k u_k / (1 − a_τ)."""
    return ((a[:, None] * u).sum(0) - a[tau] * u[tau]) / max(1 - a[tau], 1e-6)


def _decoded(a, seq, tau):
    """The held value decoded over entity tokens, without τ, renormalised."""
    out = np.zeros(N_ENT)
    for t, tok in enumerate(seq[:len(a)]):
        if tok < N_ENT and t != tau:
            out[tok] += a[t]
    return out / max(1 - a[tau], 1e-6)


def _probe(model, its, which, values, p):
    """'T' input responses: for each item and copy τ of the statement `which` ('B' or 'A'), layer by layer,
    (1 − p)(u_τ(new) − u_τ(old)) from replays of τ's token in the unchanged sequence."""
    rows, owners = [], []
    for i, it in enumerate(its):
        old, new = values(it)
        for j, tau in enumerate(it["objs"][it[which]]):
            for tok in (new, old):
                s = list(it["seq"])
                s[tau] = tok
                rows.append(s)
            owners.append((i, j, tau))
    _, rec = _record_batched(model, np.array(rows))
    out = {}
    for r, (i, j, tau) in enumerate(owners):
        out[(i, j)] = {l: (1 - p) * (rec[l]["u"][2 * r, tau] - rec[l]["u"][2 * r + 1, tau]) for l in rec}
    return out


def _terms(P, dE, R, already=False):
    """One site's terms of a pooled κ_E: ‖dE − P R‖², ‖P R‖², ‖R‖², 1 (dE already projected)."""
    PR = P @ R
    return np.array([((dE - PR) ** 2).sum(), (PR ** 2).sum(), (R ** 2).sum(), 1])


def core(model, its, p):
    """Every measurement of the module docstring on one network."""
    n_layers, n_heads, dh = len(model.blocks), model.n_heads, model.dh
    width = n_heads * dh
    logits, rec = _record_batched(model, np.array([it["seq"] for it in its]))
    logits_b, rec_b = _record_batched(model, np.array([it["seq_b"] for it in its]))
    logits_a, rec_a = _record_batched(model, np.array([it["seq_a"] for it in its]))
    pr, pr_b, pr_a = _probs(logits, its), _probs(logits_b, its), _probs(logits_a, its)
    C = np.array([it["C"] for it in its])
    out = dict(acc=float((pr.argmax(1) == C).mean()),
               follow_b=float((pr_b.argmax(1) == np.array([it["Cpp"] for it in its])).mean()),
               stay_b=float((pr_b.argmax(1) == C).mean()),
               follow_a=float((pr_a.argmax(1) == np.array([it["Cp"] for it in its])).mean()),
               p_true=float(pr[np.arange(len(its)), C].mean()))
    out.update(optima(its))
    Rn = np.zeros_like(pr)
    Rn[np.arange(len(its)), [it["Cpp"] for it in its]] += 1
    Rn[np.arange(len(its)), C] -= 1
    out["kappa_net_b"] = frames.kappa(pr_b - pr, Rn)
    probe_b = _probe(model, its, "B", lambda it: (it["C"], it["Cpp"]), p)
    probe_a = _probe(model, its, "A", lambda it: (it["B"], it["Bp"]), p)
    heads = {}
    for l in range(n_layers):
        means = _token_means(rec, its, l, width)
        W = model.blocks[l].Wv.weight.detach().numpy()
        for h in range(n_heads):
            Wh = W[h * dh:(h + 1) * dh]
            P = _projector(Wh)
            pools = {name: np.zeros(4) for name in ("E", "Ew", "T", "V", "Ea", "Ta", "XbB", "XbA", "XaA",
                                                    "brE", "brX")}
            br_cls, br_att = [], []
            dec_E, dec_R = [], []
            hop1, hop2, hop2_clean, hop2_corrupt = [], [], [], []
            cls_B, cls_A, top_B = [], [], []
            for i, it in enumerate(its):
                q = it["q"]
                a0, ab, aa = rec[l]["a"][i, h, q], rec_b[l]["a"][i, h, q], rec_a[l]["a"][i, h, q]
                u0, ub, ua = rec[l]["u"][i], rec_b[l]["u"][i], rec_a[l]["u"][i]
                posA, posB = it["objs"][it["A"]], it["objs"][it["B"]]
                hop1.append(a0[posA].sum())
                hop2.append(a0[posB].sum())
                top_B.append(a0[posB].max())
                cB = np.array(it["corruptB"])
                hop2_clean.append(a0[posB][~cB].mean() if (~cB).any() else np.nan)
                hop2_corrupt.append(a0[posB][cB].mean() if cB.any() else np.nan)
                cls_B.append(frames.site_class(a0[posB]))
                cls_A.append(frames.site_class(a0[posA]))
                R_b = (1 - p) * (means[it["Cpp"]] - means[it["C"]])
                R_a = (1 - p) * (means[it["Bp"]] - means[it["B"]])
                e_dec = np.zeros(N_ENT)
                e_dec[it["Cpp"]] += 1 - p
                e_dec[it["C"]] -= 1 - p
                for j, tau in enumerate(posB):
                    dE = P @ (_held(ab, ub, tau) - _held(a0, u0, tau))
                    PR, PT = P @ R_b, P @ probe_b[(i, j)][l]
                    terms = np.array([((dE - PR) ** 2).sum(), (PR ** 2).sum(), (R_b ** 2).sum(), 1])
                    pools["E"] += terms
                    if a0[tau] <= WHOLLY and ab[tau] <= WHOLLY:
                        pools["Ew"] += terms
                    pools["T"] += [((dE - PT) ** 2).sum(), (PT ** 2).sum(),
                                   (probe_b[(i, j)][l] ** 2).sum(), 1]
                    dV, RV = Wh @ dE, Wh @ R_b
                    pools["V"] += [((dV - RV) ** 2).sum(), (RV ** 2).sum(), 1, 1]
                    dec_E.append(_decoded(ab, it["seq_b"], tau) - _decoded(a0, it["seq"], tau))
                    dec_R.append(e_dec)
                for j, tau in enumerate(posA):
                    dE = P @ (_held(aa, ua, tau) - _held(a0, u0, tau))
                    PR, PT = P @ R_a, P @ probe_a[(i, j)][l]
                    pools["Ea"] += [((dE - PR) ** 2).sum(), (PR ** 2).sum(), (R_a ** 2).sum(), 1]
                    pools["Ta"] += [((dE - PT) ** 2).sum(), (PT ** 2).sum(),
                                    (probe_a[(i, j)][l] ** 2).sum(), 1]
                    # X: the input's response is the replayed change of the head's own input at τ
                    dX = ua[tau] - u0[tau]
                    pools["XaA"] += _terms(P, dE, dX)
                    dEb, dXb = P @ (_held(ab, ub, tau) - _held(a0, u0, tau)), ub[tau] - u0[tau]
                    pools["XbA"] += _terms(P, dEb, dXb)
                for tau in posB:
                    dEb, dXb = P @ (_held(ab, ub, tau) - _held(a0, u0, tau)), ub[tau] - u0[tau]
                    pools["XbB"] += _terms(P, dEb, dXb)
                # the bridge: from each copy of A's statement (its object, token B) to B's earlier copies
                for r in posA:
                    earlier = [t for t in posB if t < r]
                    if len(earlier) < min(2, len(posB)):
                        continue
                    ar0, arb = rec[l]["a"][i, h, r], rec_b[l]["a"][i, h, r]
                    br_cls.append(frames.site_class(ar0[earlier]))
                    br_att.append(ar0[earlier].sum())
                    for tau in earlier:
                        dEr = P @ (_held(arb, ub, tau) - _held(ar0, u0, tau))
                        pools["brE"] += _terms(P, dEr, R_b, already=False)
                        pools["brX"] += _terms(P, dEr, ub[tau] - u0[tau])

            def pooled(v):
                return dict(k=float(1 - v[0] / v[1]) if v[1] > 1e-12 else None,
                            cov=float(v[1] / v[2]) if v[2] > 0 else None, n=int(v[3]))
            cb, ca = frames.head_class(cls_B), frames.head_class(cls_A)
            heads[f"{l}.{h}"] = dict(
                hop1=float(np.mean(hop1)), hop2=float(np.mean(hop2)), top_B=float(np.mean(top_B)),
                hop2_clean=float(np.nanmean(hop2_clean)) if np.isfinite(hop2_clean).any() else None,
                hop2_corrupt=float(np.nanmean(hop2_corrupt)) if np.isfinite(hop2_corrupt).any() else None,
                cls_B=cb, cls_A=ca, **{name: pooled(v) for name, v in pools.items()},
                br_cls=frames.head_class(br_cls), br_att=float(np.mean(br_att)) if br_att else None,
                dec=frames.kappa(np.array(dec_E), np.array(dec_R)))
    out["heads"] = heads
    out["hop1_head"] = max(heads, key=lambda key: heads[key]["hop1"])
    out["hop2_head"] = max(heads, key=lambda key: heads[key]["hop2"])
    out["bridge_head"] = max(heads, key=lambda key: heads[key]["br_att"] or 0)
    out["ideal"] = ideal(its, p)
    return settings.round_floats(out)


def ideal(its, p):
    """Ceilings for an ideal weigher (uniform attention on the items and nothing else, a value map that
    passes token identity exactly): its κ for B's statement moved alone, with the input's response the
    generative one ('E', (1 − p)Δ) or the realised one at τ ('X', Δ if τ is uncorrupted, else 0); over
    B's copies at the question ('q', every copy as τ) and at the bridge ('br', B's copies before each copy
    of A's statement, at least two)."""
    pools = {name: np.zeros(2) for name in ("qE", "qX", "brE", "brX")}

    def add(prefix, clean, sites):
        for j in range(len(clean)):
            others = [c for i, c in enumerate(clean) if i != j]
            moved = float(np.mean(others)) if others else 0.0
            pools[prefix + "E"] += [(moved - (1 - p)) ** 2, (1 - p) ** 2]
            pools[prefix + "X"] += [(moved - clean[j]) ** 2, clean[j] ** 2]
    for it in its:
        clean = [not c for c in it["corruptB"]]
        add("q", clean, None)
        posB = it["objs"][it["B"]]
        for r in it["objs"][it["A"]]:
            earlier = [c for t, c in zip(posB, clean) if t < r]
            if len(earlier) >= min(2, len(posB)):
                add("br", earlier, None)
    return {name: float(1 - v[0] / v[1]) if v[1] > 0 else None for name, v in pools.items()}


def onehop(model, its, p):
    """One-hop questions 'Q1, A' on the same contexts: accuracy against the optimum (the mode of A's copies;
    Bayes under 'func'), how often the answer follows A's statement moved (a), and per head the attention
    to A's copies, weigh or select over them, and κ_E of its centre for (a) (A's copies as τ)."""
    def as_q1(seq):
        s = list(seq)
        s[-2] = QTOK[1]
        return s
    its1 = [dict(it, seq=as_q1(it["seq"]), seq_a=as_q1(it["seq_a"])) for it in its]
    n_layers, n_heads, dh = len(model.blocks), model.n_heads, model.dh
    logits, rec = _record_batched(model, np.array([it["seq"] for it in its1]))
    logits_a, rec_a = _record_batched(model, np.array([it["seq_a"] for it in its1]))
    pr, pr_a = _probs(logits, its1), _probs(logits_a, its1)
    B = np.array([it["B"] for it in its1])

    def mode_hit(objects, target):
        modes = _modes(objects)
        return (target in modes) / len(modes)
    opt = []
    for it in its1:
        objects = [it["seq"][pos] for pos in it["objs"][it["A"]]]
        opt.append(mode_hit(objects, it["B"]))
    out = dict(acc=float((pr.argmax(1) == B).mean()), opt_acc=float(np.mean(opt)),
               follow_a=float((pr_a.argmax(1) == np.array([it["Bp"] for it in its1])).mean()))
    probe = _probe(model, its1, "A", lambda it: (it["B"], it["Bp"]), p)
    heads = {}
    for l in range(n_layers):
        means = _token_means(rec, its1, l, n_heads * dh)
        W = model.blocks[l].Wv.weight.detach().numpy()
        for h in range(n_heads):
            P = _projector(W[h * dh:(h + 1) * dh])
            pool, poolT, att, top, classes = np.zeros(4), np.zeros(4), [], [], []
            for i, it in enumerate(its1):
                q = it["q"]
                a0, aa = rec[l]["a"][i, h, q], rec_a[l]["a"][i, h, q]
                posA = it["objs"][it["A"]]
                att.append(a0[posA].sum())
                top.append(a0[posA].max())
                classes.append(frames.site_class(a0[posA]))
                R = (1 - p) * (means[it["Bp"]] - means[it["B"]])
                for j, tau in enumerate(posA):
                    dE = P @ (_held(aa, rec_a[l]["u"][i], tau) - _held(a0, rec[l]["u"][i], tau))
                    PR, PT = P @ R, P @ probe[(i, j)][l]
                    pool += [((dE - PR) ** 2).sum(), (PR ** 2).sum(), (R ** 2).sum(), 1]
                    poolT += [((dE - PT) ** 2).sum(), (PT ** 2).sum(), (probe[(i, j)][l] ** 2).sum(), 1]
            heads[f"{l}.{h}"] = dict(
                att=float(np.mean(att)), top=float(np.mean(top)), cls=frames.head_class(classes),
                E=dict(k=float(1 - pool[0] / pool[1]) if pool[1] > 1e-12 else None,
                       cov=float(pool[1] / pool[2]) if pool[2] > 0 else None),
                T=dict(k=float(1 - poolT[0] / poolT[1]) if poolT[1] > 1e-12 else None))
    out["heads"] = heads
    out["hop_head"] = max(heads, key=lambda key: heads[key]["att"])
    return out


def measure(k, p, arch, L, seed, steps, step):
    """Every measurement of one checkpoint of a noisy two-hop network (and its one-hop questions)."""
    model = load(k, p, arch, L, seed, steps, step)
    out = dict(k=k, p=p, arch=arch, L=L, seed=seed, steps=steps, step=step)
    its = items(k, p)
    out.update(core(model, its, p))
    out["onehop"] = settings.round_floats(onehop(model, its, p))
    return out


def measure_cross(k_test, p_test, k, p, arch, L, seed, steps, step):
    """A network trained at (k, p) measured on test contexts of (k_test, p_test): does a head that weighs
    noisy copies still spread over clean ones?"""
    model = load(k, p, arch, L, seed, steps, step)
    out = dict(k_test=k_test, p_test=p_test, k=k, p=p, arch=arch, L=L, seed=seed, steps=steps, step=step)
    its = items(k_test, p_test)
    out.update(core(model, its, p_test))
    out["onehop"] = settings.round_floats(onehop(model, its, p_test))
    return out


def measure_exp8(arch, L, seed, step):
    """The released Experiment 6 chain network (read from exp8/models), measured by the same code with one
    clean copy per statement."""
    model = T8.load("chain", arch, L, seed, step)
    out = dict(k=1, p=0.0, arch=arch, L=L, seed=seed, step=step, source="exp8 chain")
    its = items(1, 0.0, kind="cycle")
    out.update(core(model, its, 0.0))
    out["onehop"] = settings.round_floats(onehop(model, its, 0.0))
    return out


# ------------------------------------------------------------------ runs

def run(nets, baseline=(), measure_steps=None):
    """Train the networks (k, p, arch, L, seed, steps), measure their checkpoints, and the baselines
    (arch, L, seed, step)."""
    settings.run_tasks(train, list(nets), PREFIX + "/train")
    jobs = [n + (st,) for n in nets for st in (measure_steps(n) if measure_steps else ckpts(n[-1]))]
    settings.run_tasks(measure, jobs, PREFIX + "/measure")
    if baseline:
        settings.run_tasks(measure_exp8, list(baseline), PREFIX + "/baseline")


PILOT = [(3, 0.2, "attn", 3, 0, 6000), (5, 0.3, "attn", 3, 0, 6000), (3, 0.0, "attn", 3, 0, 6000)]
CONDS = [(3, 0.2), (5, 0.3), (3, 0.0)]
FULL = [(k, p, "attn", 3, s, 26000) for (k, p) in CONDS for s in (0, 1, 2)]
# 26,000 steps proved too short for the longer contexts (no one-hop phase change in 5 of 6 runs at 20,000):
# the noisy runs are continued to 50,000; the clean-repeat control (two seeds, for compute) is trained to
# 50,000 from the start.
LONG = 50000
NOISY = [(3, 0.2, "attn", 3, s) for s in (0, 1, 2)]
CLEAN = [(3, 0.0, "attn", 3, s) for s in (0, 1)]
# Seeds 3-5 (added later): trained straight to 50,000 steps with the normal recipe, no optimiser restart.
STRAIGHT = [(3, 0.2, "attn", 3, s) for s in (3, 4, 5)]
FINAL = [n + (LONG,) for n in NOISY + STRAIGHT + CLEAN]


def recipe(n):
    """How a reported network was trained."""
    if n[:5] in NOISY:
        return "26k + continued to 50k (fresh optimiser)"
    return "straight to 50k"


def run_straight(procs=3):
    """Seeds 3-5: trained straight to LONG, every checkpoint measured, then the clean-context check for
    the seeds that answer two hops (and for seeds 1 and 2 already cached)."""
    settings.run_tasks(train, [n + (LONG,) for n in STRAIGHT], PREFIX + "/train", procs=procs)
    settings.run_tasks(measure, [n + (LONG, st) for n in STRAIGHT for st in ckpts(LONG)], PREFIX + "/measure",
                       procs=procs)
    learned = [n for n in NOISY + STRAIGHT
               if settings.load(PREFIX + "/measure", *n, LONG, LONG)["acc"] >= 0.5]
    settings.run_tasks(measure_cross, [(3, 0.0) + n + (LONG, LONG) for n in learned], PREFIX + "/cross",
                       procs=procs)


def run_long():
    """The runs reported: the noisy runs continued from 26,000 to LONG steps, the clean control trained to
    LONG, every checkpoint measured, and the baselines."""
    settings.run_tasks(train, [n + (26000,) for n in NOISY], PREFIX + "/train")
    jobs = [("more",) + n + (26000, LONG) for n in NOISY] + [("train",) + n + (0, LONG) for n in CLEAN]
    settings.run_tasks(_train_any, jobs, PREFIX + "/train_long")
    settings.run_tasks(measure, [n + (st,) for n in FINAL for st in ckpts(LONG)], PREFIX + "/measure")
    settings.run_tasks(measure_exp8, BASELINE, PREFIX + "/baseline")


def _train_any(kind, k, p, arch, L, seed, steps_from, steps):
    """train_more or (steps_from 0) train, so both run in one pool."""
    if kind == "more":
        return train_more(k, p, arch, L, seed, steps_from, steps)
    return train(k, p, arch, L, seed, steps)
BASELINE = [("attn", 3, s, st) for s in (0, 1, 2) for st in (0, 26000)] + \
           [("attn", 4, s, st) for s in (0, 1) for st in (0, 26000)] + \
           [("mlp", 3, s, st) for s in (0, 1) for st in (0, 26000)]


# ------------------------------------------------------------------ report

TRACKS = 0.5  # a centre tracks when κ_E > 0.5 (Appendix C)
ROUTE_ATT = 0.5  # a route is taken where its head puts at least this much attention on its items


def _get(name, *args):
    """A cached result, or None."""
    return settings.load(name, *args) if settings.cached(name, *args) else None


def _f(x, nd=2):
    return "–" if x is None else f"{x:.{nd}f}"


def _k(d):
    return None if d is None else d.get("k")


def route(d):
    """How a network answers two hops: by a chain at the question (a head there attends to B's copies), by
    carrying C back from B's statement to A's (a head at A's copies attends to B's earlier copies, and a
    head at the question to A's copies), or not at all."""
    if d["acc"] < 0.5:
        return "none"
    if d["heads"][d["hop2_head"]]["hop2"] >= ROUTE_ATT:
        return "chain at the question"
    if (d["heads"][d["bridge_head"]]["br_att"] or 0) >= ROUTE_ATT:
        return "carried back from B"
    return "other"


def summary_row(d, label):
    """One network's numbers: accuracy against the optima, T1, the route, and for each hop head its
    attention, weigh share and κ."""
    hq, hb, h1, oh = d["hop2_head"], d["bridge_head"], d["hop1_head"], d.get("onehop")
    H = d["heads"]
    return dict(
        net=label, acc2=d["acc"], bayes=d["bayes_acc"], maj=d["maj_acc"], follow_b=d["follow_b"],
        opt_b=d["bayes_follow_b"] if d["bayes_follow_b"] is not None else d["maj_follow_b"],
        follow_a=d["follow_a"], route=route(d),
        acc1=oh["acc"] if oh else None, opt1=oh["opt_acc"] if oh else None,
        h1=oh["hop_head"] if oh else None,
        h1_att=oh["heads"][oh["hop_head"]]["att"] if oh else None,
        h1_w=oh["heads"][oh["hop_head"]]["cls"]["share_weigh"] if oh else None,
        h1_k=_k(oh["heads"][oh["hop_head"]]["E"]) if oh else None,
        hb=hb, hb_att=H[hb]["br_att"], hb_w=H[hb]["br_cls"]["share_weigh"], hb_c=H[hb]["br_cls"]["concentrated"],
        hb_kE=_k(H[hb]["brE"]), hb_kX=_k(H[hb]["brX"]), hb_cov=H[hb]["brE"]["cov"],
        hq=hq, hq_att=H[hq]["hop2"], hq_w=H[hq]["cls_B"]["share_weigh"], hq_c=H[hq]["cls_B"]["concentrated"],
        hq_kE=_k(H[hq]["E"]), hq_kX=_k(H[hq]["XbB"]),
        hA=h1, hA_att=H[h1]["hop1"], hA_w=H[h1]["cls_A"]["share_weigh"], hA_kXb=_k(H[h1]["XbA"]),
        hA_kXa=_k(H[h1]["XaA"]),
        ideal=d.get("ideal", {}))


def _heads_at(d, keys):
    """The same heads' numbers in another checkpoint (the untrained control)."""
    H = d["heads"]
    hq, hb, h1 = keys
    oh = d.get("onehop")
    return dict(hb_att=H[hb]["br_att"], hb_w=H[hb]["br_cls"]["share_weigh"], hb_kE=_k(H[hb]["brE"]),
                hb_kX=_k(H[hb]["brX"]), hq_att=H[hq]["hop2"], hq_w=H[hq]["cls_B"]["share_weigh"],
                hq_kE=_k(H[hq]["E"]), hA_att=H[h1]["hop1"], hA_kXb=_k(H[h1]["XbA"]),
                acc2=d["acc"], follow_b=d["follow_b"])


def final_nets():
    """The trained networks reported and their final measurements."""
    out = []
    for n in FINAL:
        d = _get(PREFIX + "/measure", *n, n[-1])
        if d is not None:
            out.append((n, d))
    return out


def report_tables():
    """Every table of the report."""
    from ..tables import show
    print("Networks and recipes: " + "; ".join(f"{tag(*n)}: {recipe(n)}" for n in FINAL))
    print()
    rows = []
    for n, d in final_nets():
        rows.append((tag(*n), summary_row(d, tag(*n)), _get(PREFIX + "/measure", *n, 0)))
    base = []
    for b in BASELINE:
        if b[3] == 0:
            continue
        d = _get(PREFIX + "/baseline2", *b)
        if d is not None:
            base.append((f"exp8 chain_{b[0]}{b[1]}_s{b[2]}", summary_row(d, f"exp8 chain_{b[0]}{b[1]}_s{b[2]}"),
                         _get(PREFIX + "/baseline2", *b[:3], 0)))
    allrows = rows + base
    print("Accuracy against the optima, T1 (the answer follows the intermediate moved alone, b) against the")
    print("optimum's, the cause moved (a), the route, and one-hop accuracy against its optimum:")
    show(["network", "acc2", "Bayes", "maj", "follow b", "opt b", "follow a", "route", "acc1", "opt1"],
         [[r["net"], _f(r["acc2"]), _f(r["bayes"]), _f(r["maj"]), _f(r["follow_b"]), _f(r["opt_b"]),
           _f(r["follow_a"]), r["route"], _f(r["acc1"]), _f(r["opt1"])] for _, r, _ in allrows])
    print()
    print("The second hop at the bridge: the head at the copies of A's statement (token B) with the most")
    print("attention on B's earlier copies; weigh share and concentrated share by the paper's rule over those")
    print("copies (sites with at least two earlier copies; one for k = 1); κ_E of its centre for B's statement")
    print("moved alone, the input's response generative (E) or replayed at τ (X), coverage; [untrained]:")
    show(["network", "head", "att", "weigh", "conc", "κ_E", "κ_X", "cov", "ceil E/X", "[att", "weigh", "κ_E]"],
         [[r["net"], r["hb"], _f(r["hb_att"]), _f(r["hb_w"]), _f(r["hb_c"]), _f(r["hb_kE"]), _f(r["hb_kX"]),
           _f(r["hb_cov"]), f"{_f(r['ideal'].get('brE'))}/{_f(r['ideal'].get('brX'))}",
           _f(i and _heads_at(i, (r["hq"], r["hb"], r["hA"]))["hb_att"]),
           _f(i and _heads_at(i, (r["hq"], r["hb"], r["hA"]))["hb_w"]),
           _f(i and _heads_at(i, (r["hq"], r["hb"], r["hA"]))["hb_kE"])] for _, r, i in allrows])
    print()
    print("At the question, two-hop items: the head with the most attention on A's copies (it reads what the")
    print("bridge carried), its weigh share over them and κ of its centre for B's statement moved alone (X,")
    print("replayed input at A's copies) and for A's moved (Xa); and the head with the most attention on B's")
    print("copies (a chain at the question), its weigh and concentrated shares, κ_E and κ_X; ceilings E/X:")
    show(["network", "A-head", "att", "weigh", "κ_X b", "κ_X a", "B-head", "att", "weigh", "conc", "κ_E", "κ_X",
          "ceil E/X"],
         [[r["net"], r["hA"], _f(r["hA_att"]), _f(r["hA_w"]), _f(r["hA_kXb"]), _f(r["hA_kXa"]), r["hq"],
           _f(r["hq_att"]), _f(r["hq_w"]), _f(r["hq_c"]), _f(r["hq_kE"]), _f(r["hq_kX"]),
           f"{_f(r['ideal'].get('qE'))}/{_f(r['ideal'].get('qX'))}"] for _, r, _ in allrows])
    print()
    print("One hop (Q1 items on the same contexts): the head with the most attention on A's copies, its weigh")
    print("share, and κ_E of its centre for A's statement moved:")
    show(["network", "head", "att", "weigh", "κ_E"],
         [[r["net"], r["h1"], _f(r["h1_att"]), _f(r["h1_w"]), _f(r["h1_k"])] for _, r, _ in allrows])
    print()
    print("Every head that weighs, by site, at the bridge or at the question, and whether its centre tracks")
    print(f"(κ_E > {TRACKS}): counts per network (weighing heads / of which track):")
    cells = []
    for n, d in final_nets():
        H = d["heads"]
        br = [k for k in H if H[k]["br_cls"]["weighs"]]
        qb = [k for k in H if H[k]["cls_B"]["weighs"]]
        qa = [k for k in H if H[k]["cls_A"]["weighs"]]
        cells.append([tag(*n), f"{len(br)}/{sum((_k(H[k]['brE']) or -1) > TRACKS for k in br)}",
                      f"{len(qb)}/{sum((_k(H[k]['E']) or -1) > TRACKS for k in qb)}",
                      f"{len(qa)}/{sum((_k(H[k]['XbA']) or -1) > TRACKS for k in qa)}",
                      ", ".join(f"{k}:{_f(_k(H[k]['brE']))}" for k in br)])
    show(["network", "bridge (κ_E)", "q, B's copies (κ_E)", "q, A's copies (κ_X b)", "bridge heads: κ_E"], cells)
    print()
    print("Formation (the final network's bridge head, and its question heads over A's and over B's copies,")
    print("by checkpoint):")
    for n, d in final_nets():
        r = summary_row(d, tag(*n))
        print(f"-- {tag(*n)} (bridge {r['hb']}, question over A's copies {r['hA']}, over B's {r['hq']})")
        for st in ckpts(n[-1]):
            e = _get(PREFIX + "/measure", *n, st)
            if e is None:
                continue
            x = _heads_at(e, (r["hq"], r["hb"], r["hA"]))
            print(f"  {st:6d}  acc1 {_f(e['onehop']['acc'])}  acc2 {_f(e['acc'])}  follow b {_f(e['follow_b'])}  "
                  f"bridge att {_f(x['hb_att'])} weigh {_f(x['hb_w'])} κ_E {_f(x['hb_kE'])} κ_X {_f(x['hb_kX'])}  "
                  f"q att→A {_f(x['hA_att'])} κ_X b {_f(x['hA_kXb'])}  q att→B {_f(x['hq_att'])} weigh "
                  f"{_f(x['hq_w'])} κ_E {_f(x['hq_kE'])}")


def second_hop_row(d):
    """The second hop head on the network's route: (site and head, weigh share, κ_E, ceiling, κ_X, ceiling)."""
    r = summary_row(d, "")
    if r["route"] == "chain at the question":
        return ("q " + r["hq"], r["hq_w"], r["hq_kE"], r["ideal"].get("qE"), r["hq_kX"], r["ideal"].get("qX"))
    return ("br " + r["hb"], r["hb_w"], r["hb_kE"], r["ideal"].get("brE"), r["hb_kX"], r["ideal"].get("brX"))


def pooled_tables():
    """Per noisy seed: recipe, accuracy, T1, route and the second hop head; the clean-context check; and the
    summary pooled over the seeds that answer two hops."""
    from ..tables import show
    rows, learned = [], []
    for n in NOISY + STRAIGHT:
        d = _get(PREFIX + "/measure", *n, LONG, LONG)
        if d is None:
            continue
        r = summary_row(d, "")
        head, w, kE, cE, kX, cX = second_hop_row(d)
        init = _get(PREFIX + "/measure", *n, LONG, 0)
        hk = head.split()[1]
        k0 = None
        if init is not None:
            k0 = _k(init["heads"][hk]["E"]) if head.startswith("q") else _k(init["heads"][hk]["brE"])
        cross = _get(PREFIX + "/cross", 3, 0.0, *n, LONG, LONG)
        ck = None
        if cross is not None:
            ck = _k(cross["heads"][hk]["E"]) if head.startswith("q") else _k(cross["heads"][hk]["brE"])
        row = dict(seed=n[4], recipe=recipe(n), acc=r["acc2"], bayes=r["bayes"], follow=r["follow_b"],
                   opt=r["opt_b"], route=r["route"], head=head, w=w, kE=kE, cE=cE, kX=kX, cX=cX, k0=k0, ck=ck,
                   acc1=r["acc1"])
        rows.append(row)
        if r["route"] != "none":
            learned.append(row)
    print("Per noisy seed (k = 3, p = 0.2): recipe; two-hop accuracy [Bayes]; T1, how often the answer follows")
    print("the intermediate moved alone [optimum]; route; the second hop head on that route (q: at the question")
    print("over B's copies; br: at the bridge over B's earlier copies), its weigh share, κ_E [ceiling], κ_X")
    print("[ceiling], untrained κ_E, and κ_E on clean-repeat contexts; one-hop accuracy:")
    show(["seed", "recipe", "acc2", "T1", "route", "head", "weigh", "κ_E", "κ_X", "untr.", "clean ctx", "acc1"],
         [[str(x["seed"]), x["recipe"], f"{_f(x['acc'])} [{_f(x['bayes'])}]", f"{_f(x['follow'])} [{_f(x['opt'])}]",
           x["route"], x["head"] if x["route"] != "none" else "–", _f(x["w"]), f"{_f(x['kE'])} [{_f(x['cE'])}]",
           f"{_f(x['kX'])} [{_f(x['cX'])}]", _f(x["k0"]), _f(x["ck"]), _f(x["acc1"])] for x in rows])
    print()
    if learned:
        def stat(key):
            v = np.array([x[key] for x in learned if x[key] is not None], float)
            return f"mean {v.mean():.2f}, range {v.min():.2f}-{v.max():.2f}" if len(v) else "–"
        print(f"Pooled over the {len(learned)} of {len(rows)} noisy seeds that answer two hops "
              f"(routes: {', '.join(sorted(set(x['route'] for x in learned)))}):")
        for name, key in (("two-hop accuracy", "acc"), ("Bayes optimum", "bayes"), ("T1 (follows b)", "follow"),
                          ("second hop head, weigh share", "w"), ("its κ_E", "kE"), ("ceiling (κ_E)", "cE"),
                          ("its κ_X", "kX"), ("untrained κ_E", "k0"), ("κ_E on clean contexts", "ck")):
            print(f"  {name}: {stat(key)}")
        frac = [x["kE"] / x["cE"] for x in learned if x["kE"] is not None and x["cE"]]
        print(f"  κ_E as a share of its ceiling: mean {np.mean(frac):.2f}, range {min(frac):.2f}-{max(frac):.2f}")
        print(f"  weighing second hop heads with κ_E > {TRACKS}: {sum((x['kE'] or -1) > TRACKS for x in learned)} "
              f"of {len(learned)}")


def full_report():
    """Print every table: the pooled summary per seed, then the tables per network, then Figure 6's two-hop
    counts (what the notebook writes to reports/followups/noisy_twohop.txt)."""
    pooled_tables()
    print()
    report_tables()
    print()
    report_weigh_select()


def report():
    """Print every table, and write them to reports/followups/noisy_twohop.txt."""
    import contextlib
    import io
    import os
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        full_report()
    text = buf.getvalue()
    print(text)
    out = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                       "reports", "followups", "noisy_twohop.txt")
    with open(out, "w") as fh:
        fh.write(text)


# ------------------------------------------------------------------ the notebook's summary

def _route_head(route_name, x):
    """The second hop head's attention, weigh share and κ_E on a route, from _heads_at's or summary_row's
    numbers."""
    if route_name == "chain at the question":
        return x["hq_att"], x["hq_w"], x["hq_kE"]
    return x["hb_att"], x["hb_w"], x["hb_kE"]


def _formation(n, r):
    """The second hop head's κ_E at the last checkpoint below half two-hop accuracy and at the first at or
    above it."""
    keys = (r["hq"], r["hb"], r["hA"])
    before = after = None
    for st in ckpts(n[-1]):
        e = _get(PREFIX + "/measure", *n, st)
        if e is None:
            continue
        k = _route_head(r["route"], _heads_at(e, keys))[2]
        if e["acc"] < 0.5:
            before = k
        elif after is None:
            after = k
    return before, after


def summary():
    """Print the notebook's summary of the repeated, noisy statements ("Weighing, and understanding"), from
    the cache."""
    from .. import reports
    span = reports.span
    nets = [(n + (LONG,), _get(PREFIX + "/measure", *n, LONG, LONG)) for n in NOISY + STRAIGHT]
    nets = [(n, d) for n, d in nets if d is not None]
    learned, other = [], []
    for n, d in nets:
        r = summary_row(d, tag(*n))
        (learned if r["route"] != "none" else other).append((n, d, r))
    heads, untrained, ceilings, clean, formed = [], [], [], [], []
    for n, d, r in learned:
        att, w, kE = _route_head(r["route"], r)
        heads.append((att, w, kE))
        ceilings.append(r["ideal"].get("qE" if r["route"] == "chain at the question" else "brE"))
        init = _get(PREFIX + "/measure", *n, 0)
        if init is not None:
            untrained.append(_route_head(r["route"], _heads_at(init, (r["hq"], r["hb"], r["hA"])))[2])
        cross = _get(PREFIX + "/cross", 3, 0.0, *n, n[-1])
        if cross is not None:
            clean.append(_route_head(r["route"], _heads_at(cross, (r["hq"], r["hb"], r["hA"]))))
        formed.append(_formation(n, r))
    routes = [r["route"] for _, _, r in learned]
    base = []
    for b in BASELINE:
        d = _get(PREFIX + "/baseline2", *b) if b[3] else None
        if d is not None:
            r = summary_row(d, "")
            base.append(_route_head(r["route"], r))
    lines = [
        [f"{len(learned)} of {len(nets)} networks answer two hops: accuracy "
         f"{span([r['acc2'] for _, _, r in learned])} [Bayes {span([r['bayes'] for _, _, r in learned])}]; the "
         f"answer follows the intermediate moved alone {span([r['follow_b'] for _, _, r in learned])} [optimum "
         f"{span([r['opt_b'] for _, _, r in learned])}];",
         f"  the second hop at the question in {routes.count('chain at the question')}; at A's statements, from "
         f"which a head carries C back, in {routes.count('carried back from B')}; the {len(other)} other "
         f"networks answer two hops {span([r['acc2'] for _, _, r in other])}"],
        f"The second hop head weighs the copies of B's statement at {span([h[1] for h in heads])} of sites, and "
        f"its centre tracks the intermediate moved alone in {sum((h[2] or -1) > TRACKS for h in heads)} of "
        f"{len(heads)}: κ_E {span([h[2] for h in heads])} [an ideal average of the copies {span(ceilings)}; "
        f"untrained {span(untrained)}]",
        f"It comes to track as two-hop accuracy arrives: κ_E {span([f[0] for f in formed])} at the last "
        f"checkpoint below half accuracy, {span([f[1] for f in formed])} at the first above",
        f"With one copy of each statement (Experiment 8's {len(base)} chain networks) the second hop head "
        f"selects: attention {span([h[0] for h in base])}, weighs at {span([h[1] for h in base])} of sites, "
        f"κ_E {span([h[2] for h in base])}",
        f"Repetition, not noise, makes the heads weigh: on clean copies the same heads weigh at "
        f"{span([h[1] for h in clean])} of sites and track, κ_E {span([h[2] for h in clean])}"]
    reports.print_summary(f"Experiment 8, repeated noisy statements: each three times, a fifth of the copies "
                          f"corrupted; {len(nets)} three-layer networks", lines)


# ------------------------------------------------------------------ Figure 6's two-hop group
# Weighing or selecting (Figure 6, Appendix "Weighing and selecting") applied to every head of the two-hop
# networks at the second hop's sites, where the query's quantity is the answer C = f(B) and the items are the
# copies of B's statement (their object tokens): at the question (every copy of B's statement), and at the
# bridge (each copy of A's statement, its object token B, over B's copies before it; at least two, or the one
# copy when k = 1). Every head at a site is a unit, one per head and site, classed by the majority of its
# sites; it tracks when κ_E of its centre for the intermediate moved alone (core's 'E' at the question,
# 'brE' at the bridge) is above TRACKS. The attended average (the tick): the held value decoded from
# attention, core's 'dec' at the question and weigh_sites' at the bridge. With one copy of each statement a
# head can at most select.

CUTS = {"rule": (frames.WEIGH_MIN, frames.WEIGH_MAX, frames.WEIGH_MASS),
        "least 0.03": (0.03, frames.WEIGH_MAX, frames.WEIGH_MASS),
        "least 0.08": (0.08, frames.WEIGH_MAX, frames.WEIGH_MASS),
        "largest 0.8": (frames.WEIGH_MIN, 0.8, frames.WEIGH_MASS),
        "largest 0.95": (frames.WEIGH_MIN, 0.95, frames.WEIGH_MASS),
        "total 0.4": (frames.WEIGH_MIN, frames.WEIGH_MAX, 0.4),
        "total 0.6": (frames.WEIGH_MIN, frames.WEIGH_MAX, 0.6)}
"""The weighing rule's cut-offs (least item attention, largest, total), as fixed and moved one at a time
(Table 5b)."""


def _weighs_at(att, least, largest, total):
    """frames.site_class's 'weigh' with the cut-offs given."""
    att = np.asarray(att, float)
    return bool((att >= least).sum() >= 2 and att.max() <= largest and att.sum() >= total)


def _bridge_sites(it):
    """The bridge's sites of one item: (r, B's copies before r) for each copy r of A's statement's object with
    at least two of B's copies before it (one when k = 1), as in core."""
    posB = it["objs"][it["B"]]
    out = []
    for r in it["objs"][it["A"]]:
        earlier = [t for t in posB if t < r]
        if len(earlier) >= min(2, len(posB)):
            out.append((r, earlier))
    return out


def _weigh_sites(model, its, p):
    """Per head, at the question and at the bridge: the share of sites that weigh under each of CUTS (the
    rule's own, 'rule', is core's cls_B and br_cls), the mean attention on the items (a check against core's
    hop2 and br_att), and at the bridge κ of the held value decoded from attention for the intermediate moved
    alone (as core's 'dec' at the question)."""
    _, rec = _record_batched(model, np.array([it["seq"] for it in its]))
    _, rec_b = _record_batched(model, np.array([it["seq_b"] for it in its]))
    heads = {}
    for l in rec:
        for h in range(model.n_heads):
            out = {}
            for site in ("q", "br"):
                weighs, att, dec_E, dec_R = {c: [] for c in CUTS}, [], [], []
                for i, it in enumerate(its):
                    e_dec = np.zeros(N_ENT)
                    e_dec[it["Cpp"]] += 1 - p
                    e_dec[it["C"]] -= 1 - p
                    sites = [(it["q"], it["objs"][it["B"]])] if site == "q" else _bridge_sites(it)
                    for r, items_at in sites:
                        a0 = rec[l]["a"][i, h, r]
                        att.append(a0[items_at].sum())
                        for c, cut in CUTS.items():
                            weighs[c].append(_weighs_at(a0[items_at], *cut))
                        if site == "br":
                            ab = rec_b[l]["a"][i, h, r]
                            for tau in items_at:
                                dec_E.append(_decoded(ab, it["seq_b"], tau) - _decoded(a0, it["seq"], tau))
                                dec_R.append(e_dec)
                out[site] = dict(share={c: float(np.mean(v)) for c, v in weighs.items()}, n_sites=len(att),
                                 att=float(np.mean(att)) if att else None)
                if site == "br":
                    out[site]["dec"] = frames.kappa(np.array(dec_E), np.array(dec_R)) if dec_E else None
            heads[f"{l}.{h}"] = out
    return settings.round_floats(heads)


def weigh_sites(k, p, arch, L, seed, steps, step):
    """_weigh_sites on one checkpoint of a noisy two-hop network, on core's items (cached under
    followup/noisy_twohop/weigh)."""
    model = load(k, p, arch, L, seed, steps, step)
    return dict(k=k, p=p, arch=arch, L=L, seed=seed, steps=steps, step=step,
                heads=_weigh_sites(model, items(k, p), p))


def weigh_sites_exp8(arch, L, seed, step):
    """The same on a released Experiment 6 chain network, one clean copy of each statement (cached under
    followup/noisy_twohop/weigh_baseline)."""
    model = T8.load("chain", arch, L, seed, step)
    return dict(k=1, p=0.0, arch=arch, L=L, seed=seed, step=step, source="exp8 chain",
                heads=_weigh_sites(model, items(1, 0.0, kind="cycle"), 0.0))


SINGLE = [("attn", 3, s, 26000) for s in (0, 1, 2)] + [("mlp", 3, s, 26000) for s in (0, 1)]
"""Figure 6's single-statement networks: Experiment 6's chain networks of three layers, trained (every one
answers two hops through the chain; reports/exp8_twohop.txt)."""
REPEATED = [n + (LONG,) for n in NOISY + STRAIGHT]
"""... and the repeated-statement networks: the six noisy networks, at initialisation and at 50,000 steps."""


def run_weigh():
    """The bridge's attended average and the cut-off variants for Figure 6's two-hop group (new keys; the
    networks are read, not trained)."""
    settings.run_tasks(weigh_sites, [n + (st,) for n in REPEATED for st in (0, LONG)], PREFIX + "/weigh")
    settings.run_tasks(weigh_sites_exp8, SINGLE, PREFIX + "/weigh_baseline")


def _units(d, w, cut="rule", threshold=TRACKS):
    """One network's units for Figure 6: per head and site (question, bridge), (weighs, tracks, tracks by
    the attended average, head, site). d: core's measurement; w: weigh_sites' (None: the rule's classes from
    core, and no attended average at the bridge)."""
    out = []
    for key, H in d["heads"].items():
        for site, cls, kappa, dec in (("q", "cls_B", "E", H["dec"]), ("br", "br_cls", "brE", None)):
            if w is not None:
                weighs = w["heads"][key][site]["share"][cut] > 0.5
                if site == "br":
                    dec = w["heads"][key]["br"]["dec"]
            else:
                weighs = H[cls]["weighs"]
            k = _k(H[kappa])
            out.append((weighs, k is not None and k > threshold,
                        None if dec is None else dec > threshold, key, site))
    return out


def weigh_select_nets():
    """Figure 6's two-hop networks: [(bar, name, core's measurement, weigh_sites' or None)], for every
    network cached."""
    out = []
    for bar, nets, step in (("untrained", REPEATED, 0), ("repeated", REPEATED, LONG)):
        for n in nets:
            d = _get(PREFIX + "/measure", *n, step)
            if d is not None:
                out.append((bar, tag(*n) + f" @{step}", d, _get(PREFIX + "/weigh", *n, step)))
    for b in SINGLE:
        d = _get(PREFIX + "/baseline2", *b)
        if d is not None:
            out.append(("single", f"exp8 chain_{b[0]}{b[1]}_s{b[2]}", d, _get(PREFIX + "/weigh_baseline", *b)))
    return out


GROUPS = (("untrained", "two hops, untrained"), ("single", "two hops, single statements"),
          ("repeated", "two hops, repeated statements"))


FIGURE_BARS = ("single", "repeated")
"""The two-hop bars Figure 6 draws: the untrained one (no head weighs, none tracks) is in the table only, as
ten groups do not fit panel (a) at print size."""


def weigh_select_groups(cut="rule", threshold=TRACKS, bars=FIGURE_BARS):
    """Figure 6's two-hop groups, as exp4_streams.weigh_select_groups gives the others: (label, [(weighs,
    tracks, tracks by the attended average)]) for each of bars ('untrained', 'single', 'repeated'); [] where
    nothing is cached."""
    nets = weigh_select_nets()
    out = []
    for bar, label in [g for g in GROUPS if g[0] in bars]:
        units = [u[:3] for b, _, d, w in nets if b == bar for u in _units(d, w, cut, threshold)]
        if units:
            out.append((label, units))
    return out


def report_weigh_select():
    """Figure 6's two-hop counts (tracking/all, by the attended average in brackets), per bar, per site, per
    network; the weighing heads one by one; and the sensitivity to the κ threshold and the rule's cut-offs."""
    from ..tables import show

    def frac(units, w, which=1):
        sub = [u for u in units if u[0] == w]
        if which == 2 and any(u[2] is None for u in sub):
            return "–"
        return f"{sum(bool(u[which]) for u in sub)}/{len(sub)}"

    def cell(units):
        return (f"{frac(units, True)} [{frac(units, True, 2)}]", f"{frac(units, False)} [{frac(units, False, 2)}]")

    nets = weigh_select_nets()
    learned = {name for b, name, d, _ in nets if b == "repeated" and route(d) != "none"}
    print("Figure 6, two hops: every head of the two-hop networks at the second hop's sites, where the query's")
    print("quantity is C = f(B) and the items are the copies of B's statement (object tokens): at the question,")
    print("and at the bridge (each copy of A's statement, over B's earlier copies). One unit per head and site;")
    print("weighs by the paper's rule (frames.site_class) at a majority of its sites; tracks when κ_E of its")
    print(f"centre for the intermediate moved alone > {TRACKS}; in brackets, by the held value decoded from")
    print("attention. Counts: tracking / all, among heads that weigh and heads that select.")
    rows = []
    for bar, label in GROUPS:
        sel = [x for x in nets if x[0] == bar]
        if not sel:
            continue
        units = [u for _, _, d, w in sel for u in _units(d, w)]
        rows.append([label.split(", ", 1)[1] + f" ({len(sel)} networks)", *cell(units)])
        for site, name in (("q", "  at the question"), ("br", "  at the bridge")):
            rows.append([name, *cell([u for u in units if u[4] == site])])
        if bar == "repeated":
            for which, name in ((True, "  the networks that answer two hops"), (False, "  the others")):
                rows.append([f"{name} ({sum((n in learned) == which for _, n, _, _ in sel)})",
                             *cell([u for _, n, d, w in sel if (n in learned) == which for u in _units(d, w)])])
    show(["group", "heads that weigh", "heads that select"], rows)
    print()
    print("Per network (weigh: tracking/all; select: tracking/all), and every head that weighs at a site")
    print("(head@site: κ_E, coverage, attention on the items):")
    for bar, name, d, w in nets:
        units = _units(d, w)
        weighing = [u for u in units if u[0]]
        detail = ", ".join(
            f"{u[3]}@{u[4]}: {_f(_k(d['heads'][u[3]]['E' if u[4] == 'q' else 'brE']))}, "
            f"cov {_f(d['heads'][u[3]]['E' if u[4] == 'q' else 'brE']['cov'])}, "
            f"att {_f(d['heads'][u[3]]['hop2' if u[4] == 'q' else 'br_att'])}" for u in weighing)
        print(f"  {bar:9s} {name:38s} route {route(d):22s} weigh {frac(units, True):5s} select "
              f"{frac(units, False):6s} {detail}")
    print()
    print("Sensitivity (heads that weigh | heads that select, tracking/all): κ thresholds, and the rule's")
    print("cut-offs moved one at a time at κ > 0.5:")
    settings_rows = [(f"κ > {t}", "rule", t) for t in (0.3, 0.5, 0.7)] + [(c, c, TRACKS) for c in CUTS
                                                                           if c != "rule"]
    table = []
    for name, cut, t in settings_rows:
        row = [name]
        for bar, _ in GROUPS:
            sel = [x for x in nets if x[0] == bar]
            if cut != "rule" and any(w is None for _, _, _, w in sel):
                row.append("–")
                continue
            units = [u for _, _, d, w in sel for u in _units(d, w, cut, t)]
            row.append(f"{frac(units, True)} | {frac(units, False)}")
        table.append(row)
    show(["setting"] + [label.split(", ", 1)[1] for _, label in GROUPS], table)
    checks = []
    for _, name, d, w in nets:
        if w is None:
            continue
        for key, H in d["heads"].items():
            for site, cls, att in (("q", "cls_B", "hop2"), ("br", "br_cls", "br_att")):
                if (abs(w["heads"][key][site]["share"]["rule"] - H[cls]["share_weigh"]) > 1e-6
                        or abs((w["heads"][key][site]["att"] or 0) - (H[att] or 0)) > 1e-4):
                    checks.append(f"{name} {key}@{site}")
    print("\nCheck: weigh_sites' rule shares and attention match the measurement's at every head and site: "
          + ("yes" if not checks else "NO, at " + ", ".join(checks)))


# ------------------------------------------------------------------ figure

def _second_hop(d, r):
    """The head that does the second hop on the network's route, with its weigh share and κ_E (and the
    ceilings): at the question where it chains there, at the bridge otherwise."""
    if r["route"] == "chain at the question":
        return "q " + r["hq"], r["hq_w"], r["hq_kE"], r["ideal"].get("qE")
    return "br " + r["hb"], r["hb_w"], r["hb_kE"], r["ideal"].get("brE")


def figure(path):
    """Weigh share and κ_E of the second hop head, per network, trained (filled) and untrained (hollow)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = []
    for n, d in final_nets():
        r = summary_row(d, tag(*n))
        if r["route"] == "none":
            continue  # networks that do not answer two hops have no second hop head
        init = _get(PREFIX + "/measure", *n, 0)
        rows.append((f"k=3, p={n[1]:.1f}, seed {n[4]}", r, d, init))
    for b in BASELINE:
        if b[3] == 0:
            continue
        d = _get(PREFIX + "/baseline2", *b)
        if d is not None:
            rows.append((f"Exp. 6 chain {b[0]}{b[1]}, seed {b[2]}", summary_row(d, ""), d,
                         _get(PREFIX + "/baseline2", *b[:3], 0)))
    blue, orange, ink, muted = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e"
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 0.36 * len(rows) + 1.4), sharey=True)
    y = np.arange(len(rows))[::-1]
    for yi, (label, r, d, init) in zip(y, rows):
        head, w, k, ceil = _second_hop(d, r)
        if init is not None:
            hk = head.split()[1]
            H = init["heads"][hk]
            w0, k0 = ((H["cls_B"]["share_weigh"], _k(H["E"])) if head.startswith("q")
                      else (H["br_cls"]["share_weigh"], _k(H["brE"])))
            axes[0].plot(w0, yi, "o", mfc="none", mec=muted, ms=7, mew=1.5)
            axes[1].plot(k0, yi, "o", mfc="none", mec=muted, ms=7, mew=1.5)
        color = blue if label.startswith("k=3") else orange
        axes[0].plot(w, yi, "o", color=color, ms=8)
        axes[1].plot(k, yi, "o", color=color, ms=8)
        if ceil:
            axes[1].plot([ceil, ceil], [yi - 0.3, yi + 0.3], color=ink, lw=2)
        axes[1].text(1.02, yi, f"{head}, {r['route']}", va="center", fontsize=8, color=muted,
                     transform=axes[1].get_yaxis_transform())
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([row[0] for row in rows], fontsize=9)
    axes[0].set_xlim(-0.05, 1.05)
    axes[1].set_xlim(-0.45, 1.05)
    axes[1].axvline(0, color="#d0d0cc", lw=1, zorder=0)
    axes[1].axvline(TRACKS, color="#d0d0cc", lw=1, ls="--", zorder=0)
    axes[0].set_xlabel("share of sites where the\nsecond hop head weighs", fontsize=9)
    axes[1].set_xlabel("$\\kappa_E$ of its centre,\nintermediate moved alone", fontsize=9)
    axes[0].set_title("(a) weigh or select", fontsize=10, loc="left")
    axes[1].set_title("(b) understanding (Definition 4)", fontsize=10, loc="left")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=8)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=blue, ms=8, label="repeated noisy statements, trained"),
               Line2D([], [], marker="o", ls="", color=orange, ms=8, label="Exp. 6, one statement each, trained"),
               Line2D([], [], marker="o", ls="", mfc="none", mec=muted, ms=7, label="untrained"),
               Line2D([], [], color=ink, lw=2, label="ceiling: an ideal weigher")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.06, 0.86, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    settings.configure()
    what = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    if what == "pilot":
        run(PILOT)
    elif what == "full":
        run(FULL, BASELINE)
    elif what == "baseline":
        settings.run_tasks(measure_exp8, BASELINE, PREFIX + "/baseline")
    elif what == "baseline2":  # the baselines with the bridge, replayed-input and one-hop measures
        settings.run_tasks(measure_exp8, BASELINE, PREFIX + "/baseline2")
    elif what == "straight":
        run_straight()
    elif what == "long":
        run_long()
    elif what == "weigh":  # Figure 6's two-hop group: the bridge's attended average and the cut-off variants
        run_weigh()
        report_weigh_select()
    elif what == "report":
        report()
        import os
        figure(os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                            "reports", "followups", "noisy_twohop_fig.png"))
