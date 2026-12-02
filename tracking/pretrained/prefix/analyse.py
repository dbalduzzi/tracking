"""Experiment 1 at the token before a repeated name (run during revision as "k12"): the analysis of the
measurements (runs/meas/*.npz) and the decision rule of its specification. Prints the report (k12_report.txt)
and returns the decision counts (k12_summary.json); heads_summary() gives the per-head data of Figure 6b
(heads_natural.json).

Run: python -m tracking.pretrained.prefix.analyse [OUT.json]   (from the release folder)
"""

import os
import sys

import json

from ._store import out_path
import numpy as np

TRACKS, WEIGHS, IND, PREV, DUP = 0.5, 0.5, 0.3, 0.4, 0.3
FINAL = (("pythia-70m", "step143000"), ("pythia-160m", "step143000"), ("qwen", "main"))
CHECKPOINTS = {"pythia-70m": ("step512", "step1000", "step2000", "step4000", "step10000", "step33000", "step143000"),
               "pythia-160m": ("step1000", "step10000", "step143000")}


def load(model, rev, which):
    p = out_path("meas", f"{model}_{rev}_{which}.npz")
    return dict(np.load(p)) if os.path.exists(p) else None


def pooled(num, den, sel=None):
    if sel is not None:
        num, den = num[sel], den[sel]
    n, d = np.nansum(num, 0), np.nansum(den, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 1e-12, 1 - n / np.where(d > 1e-12, d, 1), np.nan)


def ratio(num, den, sel=None):
    if sel is not None:
        num, den = num[sel], den[sel]
    n, d = np.nansum(num, 0), np.nansum(den, 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(d > 1e-12, n / np.where(d > 1e-12, d, 1), np.nan)


def heads(d, sel=None):
    s = np.ones(len(d["ctx"]), bool) if sel is None else sel
    share = (d["cls"][s] == 0).mean(0)
    k_tau = pooled(d["nt"], d["dt"], s)
    k_all = pooled(d["na"], d["da"], s)
    att = 1 - (((1 - d["m0"][s]) ** 2 + (1 - d["m1"][s]) ** 2).sum(0) / (2 * s.sum()))
    return dict(share=share, weighs=share > WEIGHS, k=k_tau, k_all=k_all, k_att=att, mass=d["mass"][s].mean(0))


def calls(d, h, thr=TRACKS):
    ind = d["prefix"] >= IND
    ok = ~np.isnan(h["k"])
    tracks = (h["k"] > thr) & ok
    n_heads = h["k"].size
    ind_ok = ind & ok
    wt_ind = ind_ok & h["weighs"] & tracks
    n_track = int(tracks.sum())
    weigh_among_track = int((tracks & h["weighs"]).sum())
    p1 = wt_ind.sum() >= 1 and ind_ok.sum() > 0 and wt_ind.sum() >= 0.25 * ind_ok.sum() \
        and weigh_among_track > n_track / 2
    c1 = n_track > 0 and (n_track - weigh_among_track) > n_track / 2
    c2 = n_track < 0.01 * n_heads and not (ind & tracks).any()
    p1_call = "for" if p1 else ("against" if (c1 or c2) else "inconclusive")
    # recency
    last = ~np.isnan(d["cn_den"][:, 0, 0])
    c_new = ratio(d["cn_num"], d["cn_den"], last)
    c_old = ratio(d["co_num"], d["co_den"], last)
    age = d["age"][last]
    nit = d["nitems"][last]
    a_new = age[:, :, :, 0].mean(0)
    a_old = np.stack([age[i, :, :, min(nit[i], age.shape[-1]) - 1] for i in range(len(nit))]).mean(0)
    wi = ind & h["weighs"]
    n_wi = int(wi.sum())
    more_c = int((c_new[wi] > c_old[wi]).sum())
    more_a = int((a_new[wi] > a_old[wi]).sum())
    if n_wi < 3:
        p2_call = "inconclusive (fewer than three weighing induction heads)"
    elif more_c > n_wi / 2 and more_a > n_wi / 2:
        p2_call = "for"
    elif more_c <= n_wi / 2:
        p2_call = "against"
    else:
        p2_call = "inconclusive"
    return dict(n_heads=n_heads, n_ind=int(ind.sum()), n_ind_ok=int(ind_ok.sum()), n_ind_weigh=int((ind & h["weighs"]).sum()),
                n_ind_track=int((ind_ok & tracks).sum()), n_ind_wt=int(wt_ind.sum()), n_track=n_track,
                n_weigh=int(h["weighs"].sum()), weigh_among_track=weigh_among_track, p1=p1_call, c1=bool(c1),
                c2=bool(c2), n_wi=n_wi, more_c=more_c, more_a=more_a, p2=p2_call, c_new=c_new, c_old=c_old,
                a_new=a_new, a_old=a_old, tracks=tracks)


def f(x, p=2):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{p}f}"


def report(model, rev, which, d, out):
    h = heads(d)
    c = calls(d, h)
    L, H = h["k"].shape
    ind = d["prefix"] >= IND
    top = np.unravel_index(np.argmax(d["prefix"]), d["prefix"].shape)
    print(f"== {model} {rev} {which}: {L}x{H} heads, {len(d['ctx'])} sites, {d['ctx'].max() + 1} passages")
    print(f"  model: C top-1 at the prefix {d['top_c'].mean():.2f}; C' top-1 after the rename {d['top_c2'].mean():.2f};"
          f" median p(C) {np.median(np.exp(d['lp_c'])):.2f}, p(C') {np.median(np.exp(d['lp_c2'])):.2f}")
    print(f"  heads: weigh {c['n_weigh']}, track (κ_τ>{TRACKS}) {c['n_track']} ({c['n_track'] / c['n_heads']:.1%}), "
          f"of which weigh {c['weigh_among_track']}")
    print(f"  induction heads (prefix ≥ {IND}): {c['n_ind']} (with leverage {c['n_ind_ok']}); weigh {c['n_ind_weigh']}; "
          f"track {c['n_ind_track']}; weigh & track {c['n_ind_wt']}")
    print(f"  the induction head {top[0]}.{top[1]} (prefix {d['prefix'][top]:.2f}): share weigh {h['share'][top]:.2f}, "
          f"κ_τ {f(h['k'][top])}, κ_all {f(h['k_all'][top])}, κ_att {f(h['k_att'][top])}, mass {h['mass'][top]:.2f}, "
          f"c_new {f(c['c_new'][top])}, c_old {f(c['c_old'][top])}, a_new {c['a_new'][top]:.3f}, "
          f"a_old {c['a_old'][top]:.3f}")
    if ind.any():
        print(f"  induction heads: median κ_τ {f(np.nanmedian(h['k'][ind]))}, κ_all {f(np.nanmedian(h['k_all'][ind]))},"
              f" κ_att {f(np.nanmedian(h['k_att'][ind]))}, share weigh {np.median(h['share'][ind]):.2f}, "
              f"mass {np.median(h['mass'][ind]):.2f}")
    print(f"  P1 {c['p1']} (C1 {c['c1']}, C2 {c['c2']}); P2 {c['p2']} (weighing induction heads {c['n_wi']}; "
          f"c_new>c_old {c['more_c']}, a_new>a_old {c['more_a']})")
    wi = ind & h["weighs"]
    if wi.any():
        print(f"    weighing induction heads: median c_new {f(np.nanmedian(c['c_new'][wi]), 3)}, c_old "
              f"{f(np.nanmedian(c['c_old'][wi]), 3)}; median a_new {np.median(c['a_new'][wi]):.3f}, "
              f"a_old {np.median(c['a_old'][wi]):.3f}")
    for thr in (0.3, 0.7):
        cc = calls(d, h, thr)
        print(f"  κ>{thr}: track {cc['n_track']} (weigh {cc['weigh_among_track']}); induction weigh&track "
              f"{cc['n_ind_wt']}/{cc['n_ind_ok']}; P1 {cc['p1']}")
    nm = d["p_first"] < 0.1
    if nm.sum() >= 20 and nm.sum() < len(nm):
        hn = heads(d, nm)
        cn = calls(d, hn)
        print(f"  not memorised (p(C) after the first P < 0.1; {nm.sum()} sites, model C' top-1 "
              f"{d['top_c2'][nm].mean():.2f}): track {cn['n_track']} (weigh {cn['weigh_among_track']}); induction "
              f"weigh&track {cn['n_ind_wt']}/{cn['n_ind_ok']}; P1 {cn['p1']}; induction median κ_τ "
              f"{f(np.nanmedian(hn['k'][ind]))}")
    types = dict(prev=d["prev"] >= PREV, induction=ind, dup=d["dup"] >= DUP)
    tr = c["tracks"]
    print("  tracking heads (layer.head: κ_τ, κ_all, κ_att, share weigh, mass, prefix, prev, dup):")
    for l, hh in zip(*np.where(tr)):
        print(f"    {l}.{hh}: {h['k'][l, hh]:.2f}, {f(h['k_all'][l, hh])}, {h['k_att'][l, hh]:.2f}, "
              f"{h['share'][l, hh]:.2f}, {h['mass'][l, hh]:.2f}, {d['prefix'][l, hh]:.2f}, {d['prev'][l, hh]:.2f}, "
              f"{d['dup'][l, hh]:.2f}")
    print("  induction heads (layer.head: κ_τ, κ_att, share weigh, mass, prefix, c_new, c_old):")
    for l, hh in zip(*np.where(ind)):
        print(f"    {l}.{hh}: {f(h['k'][l, hh])}, {h['k_att'][l, hh]:.2f}, {h['share'][l, hh]:.2f}, "
              f"{h['mass'][l, hh]:.2f}, {d['prefix'][l, hh]:.2f}, {f(c['c_new'][l, hh], 3)}, {f(c['c_old'][l, hh], 3)}")
    print(f"  all heads: P(track|weigh) {f(((h['weighs'] & tr).sum() / max(h['weighs'].sum(), 1)))}, P(track|select)"
          f" {f(((~h['weighs'] & tr).sum() / max((~h['weighs']).sum(), 1)))}; tracking heads by type: "
          + ", ".join(f"{k} {int((v & tr).sum())}/{int(v.sum())}" for k, v in types.items()))
    print()
    out[f"{model}_{rev}_{which}"] = {k: v for k, v in c.items() if not isinstance(v, np.ndarray)}


def main():
    out = {}
    for which in ("natural", "templated"):
        for model, rev in FINAL:
            d = load(model, rev, which)
            if d is None:
                print(f"{model} {rev} {which}: not measured\n")
                continue
            report(model, rev, which, d, out)
    print("== over Pythia's training (natural / templated): induction heads, of them weigh&track; heads tracking; "
          "the induction head's κ_τ; largest prefix score")
    for model, revs in CHECKPOINTS.items():
        for rev in revs:
            parts = []
            for which in ("natural", "templated"):
                d = load(model, rev, which)
                if d is None:
                    parts.append("-")
                    continue
                h = heads(d)
                c = calls(d, h)
                top = np.unravel_index(np.argmax(d["prefix"]), d["prefix"].shape)
                parts.append(f"ind {c['n_ind']} w&t {c['n_ind_wt']}, track {c['n_track']}, top {top[0]}.{top[1]} "
                             f"κ_τ {f(h['k'][top])}, prefix {d['prefix'].max():.2f}, P1 {c['p1']}, P2 {c['p2'][:12]}")
            print(f"  {model} {rev:>10s}: " + " | ".join(parts))
    return out


def heads_summary(which="natural"):
    """The per-head data of Figure 6b at the final checkpoints, as shipped in heads_natural.json."""
    from ... import exp1_prefix
    note = exp1_prefix.load()["note"]
    out = dict(note=note, tracks=TRACKS, weighs=WEIGHS, induction_min=IND, models={})
    for model, rev in FINAL:
        d = load(model, rev, which)
        h = heads(d)
        L, H = h["k"].shape
        out["models"][model] = dict(
            revision=rev, layers=int(L), heads=int(H), sites=int(len(d["ctx"])), passages=int(d["ctx"].max() + 1),
            kappa=[[None if np.isnan(v) else float(v) for v in row] for row in h["k"]],
            share_weighing=[[float(v) for v in row] for row in h["share"]],
            prefix_score=[[float(v) for v in row] for row in d["prefix"]])
    return out


if __name__ == "__main__":
    res = main()
    if len(sys.argv) > 1:
        with open(sys.argv[1], "w") as f:
            json.dump(res, f)
