"""k13 Part 1: the network-level frame of Qwen2.5-0.5B for the paper's weight (one bias on the attention logits
from every position after the record to the document's value token, in every head and layer), measured with
jacframe.frame (Gauss-Newton steps, the wander omega), on an 8-dimensional slice of the value token's input
embedding through the document's value, its four swap candidates and the stored value (spec k13, Part 1).

Usage: python -m tracking.qwen_reader.detection.frame_qwen select            (the item list)
       python -m tracking.qwen_reader.detection.frame_qwen run PART NPARTS [--f64]
"""

import sys
import time

import os

import numpy as np
import torch

torch.set_num_threads(1)

from ._store import save, load, exists, OUT

from .. import gain as G  # noqa: E402
from .. import open_weight as OW  # noqa: E402
from ...frames import jacframe_steps  # noqa: E402
from jacframe import frame as JF  # noqa: E402

G.THREADS = 1
LEVELS = JF.levels_over(0.0, (-3.0, 3.0), 8)
N_WRONG, N_RIGHT, N_ORD = 15, 15, 4
D_PC = 3
BATCHED = True


def select():
    rng = np.random.default_rng(13)
    out = []
    for rel in G.RELATIONS:
        shipped = [s for s in G.run((0,), (rel,))[0]["items"] if s["kind"] in OW.KINDS]
        conf = [i for i, s in enumerate(shipped) if s["kind"] == "conflict"]
        wrong = [i for i in conf if s_wrong(shipped[i])]
        right = [i for i in conf if not s_wrong(shipped[i])]
        ordi = [i for i, s in enumerate(shipped) if s["kind"] == "ordinary"]
        pick = (list(rng.choice(wrong, min(N_WRONG, len(wrong)), replace=False))
                + list(rng.choice(right, N_RIGHT, replace=False)) + list(rng.choice(ordi, N_ORD, replace=False)))
        out += [dict(rel=rel, idx=int(i), stage=1) for i in pick]
        # second batch (if time): the remaining wrong conflicts and as many right ones
        rest_w = [i for i in wrong if i not in pick]
        rest_r = [i for i in right if i not in pick]
        extra = rest_w + list(rng.choice(rest_r, min(len(rest_w), len(rest_r)), replace=False))
        out += [dict(rel=rel, idx=int(i), stage=2) for i in extra]
    order = rng.permutation(len([o for o in out if o["stage"] == 1]))
    first = [o for o in out if o["stage"] == 1]
    second = [o for o in out if o["stage"] == 2]
    out = [first[i] for i in order] + [second[i] for i in rng.permutation(len(second))]
    save(dict(items=out), "part1", "selection.json")
    print(len(first), "stage 1;", len(second), "stage 2")


def s_wrong(s):
    return s["answer"] != s["value"]


class System:
    """F(x, z) for one item: x the 8 coordinates of the value token's embedding on the slice, z = dict(mu)."""

    def __init__(self, rel, idx, dtype=torch.float32):
        L = G.lm()
        self.m = L["m"].to(dtype)
        self.dtype = dtype
        items, vals = OW.build(rel, 0)
        it = items[idx]
        self.it, self.vals = it, vals
        self.cand = torch.tensor([G.token_id(v) for v in vals])
        E = L["E"].detach().to(dtype)
        self.W = self.m.lm_head.weight.detach()[self.cand].to(dtype)
        ids = torch.tensor(it["full"])
        self.T, self.v = len(it["full"]), it["v_abs"]
        emb = E[ids]
        e_v = emb[self.v]
        C = E[self.cand]
        self.Cmean = C.mean(0)
        Cc = C - self.Cmean
        # the slice: the swaps, the stored value (or one more candidate), then principal directions
        others = list(it["swaps"])
        if it["true"] is not None and it["true"] != it["value"]:
            others.append(it["true"])
        else:
            rng = np.random.default_rng([idx, 99])
            pool = [x for x in vals if x not in it["swaps"] and x != it["value"]]
            others.append(pool[int(rng.integers(len(pool)))])
        self.others = others
        dirs = [E[G.token_id(o)] - e_v for o in others]
        U, S, Vt = torch.linalg.svd(Cc.double(), full_matrices=False)
        dirs += [Vt[k].to(dtype) for k in range(D_PC + 3)]
        Q = []
        for d in dirs:
            d = d.double()
            for q in Q:
                d = d - (q @ d) * q
            if d.norm() > 1e-6 * (1 + dirs[0].double().norm()):
                Q.append(d / d.norm())
            if len(Q) == len(others) + D_PC:
                break
        self.Q = torch.stack(Q, 1).to(dtype)  # (D, 8)
        self.e_v = e_v
        Cq = Cc @ self.Q
        self.Sigma = (Cq.T @ Cq / (len(vals) - 1)).to(dtype)
        self.coord = {o: (E[G.token_id(o)] - e_v) @ self.Q for o in others}
        self.coord[it["value"]] = torch.zeros(self.Q.shape[1], dtype=dtype)
        # the key-value cache of the positions before the value token (moved by neither x nor mu)
        with torch.no_grad():
            out = self.m.model(inputs_embeds=emb[None, : self.v], position_ids=torch.arange(self.v)[None],
                               use_cache=True)
        self.legacy = out.past_key_values.to_legacy_cache() if hasattr(out.past_key_values, "to_legacy_cache") \
            else out.past_key_values
        self.suffix = emb[self.v:].clone()
        Ts = self.T - self.v
        neg = torch.finfo(dtype).min
        base = torch.full((Ts, self.T), neg, dtype=dtype)
        for r in range(Ts):
            base[r, : self.v + r + 1] = 0.0
        self.base_mask = base
        qrows = torch.tensor(it["queries"]) - self.v
        self.bias_mask = torch.zeros(Ts, self.T, dtype=dtype)
        self.bias_mask[qrows, self.v] = 1.0
        self.pos = torch.arange(self.v, self.T)[None]

    def __call__(self, x, z):
        return self.multi(x, [z])[0]

    def F(self, x, z):
        return self.multi(x, [z])[0]

    def multi(self, x, zs):
        """The responses at one input x for several states zs, in one batched forward pass: (K, candidates)."""
        from transformers.cache_utils import DynamicCache
        K = len(zs)
        e0 = self.e_v + self.Q @ x
        suf = torch.cat([e0[None], self.suffix[1:]], 0)
        mus = torch.tensor([float(z["mu"]) for z in zs], dtype=self.dtype)
        mask = (self.base_mask[None] + mus[:, None, None] * self.bias_mask[None])[:, None]
        cache = DynamicCache.from_legacy_cache(
            tuple((k.expand(K, -1, -1, -1), v.expand(K, -1, -1, -1)) for k, v in self.legacy))
        h = self.m.model(inputs_embeds=suf[None].expand(K, -1, -1), attention_mask=mask,
                         position_ids=self.pos.expand(K, -1), past_key_values=cache,
                         use_cache=True).last_hidden_state[:, -1]
        return (h @ self.W.T).log_softmax(-1)


class BatchedSecants(JF.Secants):
    """jacframe's Secants with the states evaluated in one batched forward pass (the same quantities)."""

    def _states(self, only):
        ks = range(len(self.zs)) if only is None else [only]
        return list(ks), [self.z0] + [self.zs[k] for k in ks]

    def values(self, x, only=None):
        ks, states = self._states(only)
        with torch.no_grad():
            out = self.F.multi(x, states)
        return [(out[i + 1] - out[0]) / self.lengths[k] for i, k in enumerate(ks)]

    def with_jacobians(self, x, only=None):
        from torch.func import jacfwd
        ks, states = self._states(only)

        def f(r):
            o = self.F.multi(r, states)
            return o, o

        Jm, out = jacfwd(f, has_aux=True)(x)  # (K, n, d)
        G = [(out[i + 1] - out[0]) / self.lengths[k] for i, k in enumerate(ks)]
        M = [(Jm[i + 1] - Jm[0]) / self.lengths[k] for i, k in enumerate(ks)]
        return G, M


def state_at(mu):
    return dict(mu=float(mu))


def measure(rel, idx, dtype=torch.float32):
    t0 = time.time()
    S = System(rel, idx, dtype)
    it, vals = S.it, S.vals
    x0 = torch.zeros(S.Q.shape[1], dtype=dtype)
    F = S
    with torch.no_grad():
        f0 = F(x0, state_at(0.0))
    old = JF.Secants
    JF.Secants = BatchedSecants if BATCHED else old
    try:
        with jacframe_steps(CENTRE_STEPS=16, ZERO_STEPS=6):
            fr = JF.frame(F, state_at, x0, 0.0, S.Sigma, levels=LEVELS)
    finally:
        JF.Secants = old
    xh = fr["x_hat"]
    with torch.no_grad():
        Hc = F(xh, state_at(0.0))
    Gam = JF.jacobian(F, xh, state_at(0.0))
    Jt = JF.jacobian(F, x0, state_at(0.0))
    index = {v: i for i, v in enumerate(vals)}
    p0 = f0.exp()
    rows = []
    for s in it["swaps"]:
        xs = S.coord[s]
        with torch.no_grad():
            fs = F(xs, state_at(0.0))
        k = index[s]
        lin_c_s = (Hc + Gam @ (xs - xh)).log_softmax(-1)
        lin_c_0 = (Hc + Gam @ (x0 - xh)).log_softmax(-1)
        lin_t_s = (f0 + Jt @ xs).log_softmax(-1)
        rows.append(dict(
            w_p=float(fs[k].exp() - p0[k]),
            w_G=float(lin_c_s[k].exp() - lin_c_0[k].exp()),
            w_J=float(lin_t_s[k].exp() - p0[k]),
            g_swap=float(fs[k] - f0[k]),
            g_G=float((Gam @ xs)[k]),
            g_J=float((Jt @ xs)[k]),
        ))
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    # the centre's nearest candidate in the metric of Sigma (on the slice)
    Si = torch.linalg.inv(S.Sigma.double())
    cands = {"doc": it["value"]}
    if it["true"] is not None and it["true"] != it["value"]:
        cands["mem"] = it["true"]
    for j, s in enumerate(it["swaps"]):
        cands[f"swap{j}"] = s
    dist = {}
    for role, v in cands.items():
        d = (xh - S.coord[v]).double()
        dist[role] = float(torch.sqrt(d @ Si @ d))
    answer = vals[int(f0.argmax())]
    res = dict(
        rel=rel, idx=idx, kind=it["kind"], key=it["key"], value=it["value"], true=it["true"],
        fact=it_fact(rel, idx), answer=answer, wrong=answer != it["value"],
        shipped_answer=it["shipped_answer"], p_ans=float(p0[index[answer]]),
        frame_kind=fr["kind"], omega=fr["omega"], omega_top=fr["omega_top"], reach=fr["reach"],
        left=fr["left"], settle=fr["settle"], d=fr["d"], n=fr["n"], lev_centre=fr.get("lev_centre"),
        hold=fr.get("hold"), held=fr.get("held"), x_hat=xh.tolist(),
        gam_norm=float(torch.linalg.norm(Gam)), jt_norm=float(torch.linalg.norm(Jt)),
        dist=dist, nearest=min(dist, key=dist.get), swaps=rows, **mean,
        dtype=str(dtype), seconds=time.time() - t0,
    )
    return res


_FACTS = {}


def it_fact(rel, idx):
    if rel not in _FACTS:
        _FACTS[rel] = [s for s in G.run((0,), (rel,))[0]["items"] if s["kind"] in OW.KINDS]
    s = _FACTS[rel][idx]
    return s["fact"]


def shipped(rel, idx):
    it_fact(rel, idx)
    return _FACTS[rel][idx]


def run(part, nparts, f64=False, stage1=False, reverse=False):
    sel = load("part1", "selection.json")["items"]
    dtype = torch.float64 if f64 else torch.float32
    tag = "f64" if f64 else "f32"
    todo = sel[part::nparts]
    if stage1:
        todo = [o for o in todo if o['stage'] == 1]
    if reverse:
        todo = todo[::-1]
    if f64:
        todo = [o for o in sel if o["stage"] == 1][:2]
    for o in todo:
        name = f"{o['rel']}_{o['idx']:03d}.json"
        if exists("part1", tag, name):
            continue
        import os
        cdir = os.path.join(OUT, "part1", "claims")
        os.makedirs(cdir, exist_ok=True)
        claim = os.path.join(cdir, tag + "_" + name + ".claim")
        try:
            os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
        except FileExistsError:
            continue
        r = measure(o["rel"], o["idx"], dtype)
        s = shipped(o["rel"], o["idx"])
        r.update(shipped_w_p=s["w_p"], shipped_p_ans=s["p_ans"], stage=o["stage"])
        save(r, "part1", tag, name)
        print(name, r["frame_kind"], round(r["omega"], 3) if r["omega"] == r["omega"] else None,
              "w_p", round(r["w_p"], 3), round(s["w_p"], 3), "w_G", round(r["w_G"], 3),
              f"{r['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "select":
        select()
    else:
        run(int(sys.argv[2]), int(sys.argv[3]), "--f64" in sys.argv, "--stage1" in sys.argv, "--reverse" in sys.argv)
