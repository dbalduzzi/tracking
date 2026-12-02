"""k12: every head of one model at the prefix sites (specification: runs/k12_spec.md in the cache).

Run: python -m tracking.pretrained.prefix.measure <model> <rev> <set>   (from the release folder; model pythia-70m|pythia-160m|qwen, rev
step143000|main|stepN, set natural|templated); writes runs/meas/<model>_<rev>_<set>.npz.

Per (site, layer, head), with the query q at the prefix P and the items the trigger's earlier continuations:
  cls              frames.site_class over the items (0 weigh, 1 concentrated, 2 elsewhere, 3 single)
  mass, self, sink attention on the items, on q itself, on position 0
  age              attention on the items by age (0 = newest), padded with nan to MAX_AGE
  nt, dt           κ terms for the centre for the newest earlier continuation τ (held value v_<τ), consistent
                   rename, input metric (names.kappa_terms; zero without leverage 1 − a_τ < 0.05)
  na, da           the same summed over every earlier continuation j
  m0, m1           the attended average: attention on the older continuations renormalised without τ, before
                   and after the rename
and at the last site of each passage (else nan):
  cn_num, cn_den   the head output's coefficient on the newest continuation when it alone is renamed
  co_num, co_den   ... on the oldest when it alone is renamed
Per site: lp_c, lp_c2 (log-prob of C at q in the original, of C' in the rename), top_c, top_c2; per passage
p_first (probability of C after the first P). Per head: prev, prefix, dup (names.head_types).
"""

import os
import sys
import time

from ._store import out_path
import json
import numpy as np
import torch

torch.set_num_threads(1)
from ... import frames
from .. import names

CLASSES = names.CLASSES
MAX_AGE = 8


def path(model, rev, which):
    return out_path("meas", f"{model}_{rev}_{which}.npz")


def forward_full(model, cap, ids):
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids]), use_cache=False, output_attentions=True)
    att = torch.stack([a[0] for a in out.attentions]).double()
    V = torch.stack([cap.v[l][0] for l in range(len(out.attentions))]).double()
    return att, V, torch.log_softmax(out.logits[0].double(), -1)


def coefficient(M, before, after, q, k):
    """⟨P_E Δo, P_E Δv_k⟩ and ‖P_E Δv_k‖² per (layer, head); o the head's output at q."""
    o0 = torch.einsum("lht,lhtd->lhd", before[0][:, :, q], before[1])
    o1 = torch.einsum("lht,lhtd->lhd", after[0][:, :, q], after[1])
    dv = after[1][:, :, k] - before[1][:, :, k]
    do = o1 - o0
    return torch.einsum("lhd,lhde,lhe->lh", do, M, dv), torch.einsum("lhd,lhde,lhe->lh", dv, M, dv)


def main(model_key, rev, which):
    model, tok = names.load_model(model_key, rev)
    tk = "qwen" if model_key == "qwen" else "pythia"
    with open(out_path(f"contexts_{which}.json")) as f:
        recs = json.load(f)
    keys = ("cls", "mass", "self", "sink", "age", "nt", "dt", "na", "da", "m0", "m1", "cn_num", "cn_den", "co_num",
            "co_den", "lp_c", "lp_c2", "top_c", "top_c2", "ctx", "q", "nitems", "p_first")
    rows = {k: [] for k in keys}
    t0 = time.time()
    with names.Values(model) as cap:
        prev, prefix, dup = names.head_types(model, tok, cap)  # the induction heads, fixed before any centre
        M = cap.metric()
        for ci, r in enumerate(recs):
            t = r["tok"][tk]
            runs = {k: forward_full(model, cap, t["ids"][k]) for k in ("orig", "rename", "new_only", "old_only")}
            before, after = runs["orig"][:2], runs["rename"][:2]
            lp0, lp1 = runs["orig"][2], runs["rename"][2]
            p_first = float(lp0[t["prefix_pos"][0], t["c"]].exp())
            for q in t["sites"]:
                items = [i + 1 for i in t["prefix_pos"] if i < q]
                a = before[0][:, :, q, :]
                L, H = a.shape[:2]
                on = a[:, :, items].numpy()
                rows["cls"].append(np.array([[CLASSES.index(frames.site_class(on[l, h])) for h in range(H)]
                                             for l in range(L)]))
                rows["mass"].append(on.sum(-1))
                rows["self"].append(a[:, :, q].numpy())
                rows["sink"].append(a[:, :, 0].numpy())
                age = np.full((L, H, MAX_AGE), np.nan)
                rev_on = on[..., ::-1][..., :MAX_AGE]
                age[..., :rev_on.shape[-1]] = rev_on
                rows["age"].append(age)
                tau = items[-1]
                n_, d_, _, _ = names.kappa_terms(M, before, after, q, tau)
                rows["nt"].append(n_.numpy())
                rows["dt"].append(d_.numpy())
                na = torch.zeros((L, H), dtype=torch.float64)
                da = torch.zeros((L, H), dtype=torch.float64)
                for j in items:
                    n_, d_, _, _ = names.kappa_terms(M, before, after, q, j)
                    na += n_
                    da += d_
                rows["na"].append(na.numpy())
                rows["da"].append(da.numpy())
                for key, run in (("m0", before), ("m1", after)):
                    aq = run[0][:, :, q, :]
                    atau = aq[:, :, tau]
                    rows[key].append((aq[:, :, items[:-1]].sum(-1) / (1 - atau).clamp_min(1e-12)).numpy())
                if q == t["last_site"]:
                    cn = coefficient(M, before, runs["new_only"][:2], q, items[-1])
                    co = coefficient(M, before, runs["old_only"][:2], q, items[0])
                    vals = [x.numpy() for x in cn + co]
                else:
                    vals = [np.full((L, H), np.nan)] * 4
                for key, x in zip(("cn_num", "cn_den", "co_num", "co_den"), vals):
                    rows[key].append(x)
                rows["lp_c"].append(float(lp0[q, t["c"]]))
                rows["lp_c2"].append(float(lp1[q, t["c2"]]))
                rows["top_c"].append(bool(lp0[q].argmax() == t["c"]))
                rows["top_c2"].append(bool(lp1[q].argmax() == t["c2"]))
                rows["ctx"].append(ci)
                rows["q"].append(q)
                rows["nitems"].append(len(items))
                rows["p_first"].append(p_first)
            if ci % 50 == 0:
                print(f"{model_key} {rev} {which}: {ci}/{len(recs)} in {time.time() - t0:.0f} s", flush=True)
    out = {k: np.stack(v) if isinstance(v[0], np.ndarray) else np.array(v) for k, v in rows.items()}
    out.update(prev=prev, prefix=prefix, dup=dup)
    p = path(model_key, rev, which)
    np.savez_compressed(p + ".tmp.npz", **out)
    os.replace(p + ".tmp.npz", p)
    print(f"{model_key} {rev} {which}: {len(out['ctx'])} sites in {time.time() - t0:.0f} s -> {p}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:4])
