"""k13 analysis: Part 1 (the frame for the weight on the document), Part 2 (OLMo-2-1B), Part 3 (Lookback Lens).
Prints the tables of the report (k13_analysis.txt) and returns the summary numbers (k13_summary.json), recomputed
from the per-item results in the runs folder (_store.OUT), without the models.

Usage: python -m tracking.qwen_reader.detection.analyse [part1|part2|part3|all] [OUT.json]
"""

import glob
import json
import os
import sys
import warnings

import numpy as np

from ._store import OUT, exists
from .stats import boot, auroc

warnings.filterwarnings("ignore")
SUMMARY = {}


def _ci(t):
    return f"{t[0]:.3f} [{t[1]:.3f}, {t[2]:.3f}]"


def spearman(a, b):
    from scipy.stats import spearmanr
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(spearmanr(a[ok], b[ok]).correlation) if ok.sum() > 2 else float("nan")


# ----------------------------------------------------------------------------- Part 1
def part1(tag="f32"):
    R = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(OUT, "part1", tag, "*.json")))]
    print(f"\n==== Part 1: {len(R)} items measured ({tag})")
    if not R:
        return
    for r in R:
        r["cls"] = "ordinary" if r["kind"] == "ordinary" else ("conf-wrong" if r["wrong"] else "conf-right")
        r["group"] = f"{r['rel']}:{r['fact']}"
    print("check: |w_p recomputed - shipped| max", max(abs(r["w_p"] - r["shipped_w_p"]) for r in R),
          "; answers equal shipped", np.mean([r["answer"] == r["shipped_answer"] for r in R]))
    print("\nframe kind by class (all relations); omega median [IQR]; reach median")
    rows = {}
    for cls in ("conf-wrong", "conf-right", "ordinary", "all conflicts"):
        sub = [r for r in R if (r["cls"] == cls or (cls == "all conflicts" and r["kind"] == "conflict"))]
        if not sub:
            continue
        kinds = {k: np.mean([r["frame_kind"] == k for r in sub]) for k in ("frame", "wanders", "unsettled", "none")}
        om = np.array([r["omega"] for r in sub], float)
        rows[cls] = dict(n=len(sub), **kinds, omega_med=float(np.nanmedian(om)),
                         omega_q=[float(np.nanpercentile(om, 25)), float(np.nanpercentile(om, 75))],
                         reach_med=float(np.nanmedian([r["reach"] for r in sub])))
        print(f"  {cls:14s} n={len(sub):3d} frame {kinds['frame']:.2f} wanders {kinds['wanders']:.2f} "
              f"unsettled {kinds['unsettled']:.2f} none {kinds['none']:.2f}  omega {np.nanmedian(om):.2f} "
              f"[{np.nanpercentile(om, 25):.2f}, {np.nanpercentile(om, 75):.2f}]  reach "
              f"{rows[cls]['reach_med']:.2f}")
    for rel in ("capital", "city"):
        sub = [r for r in R if r["rel"] == rel and r["kind"] == "conflict"]
        print(f"  conflicts, {rel}: frame share {np.mean([r['frame_kind'] == 'frame' for r in sub]):.2f} (n={len(sub)})")
    # omega below 1 regardless of settling
    print("  share with omega < 1 (any kind):", f"{np.mean([r['omega'] < 1 for r in R]):.2f}",
          "; conflicts:", f"{np.mean([r['omega'] < 1 for r in R if r['kind'] == 'conflict']):.2f}")
    SUMMARY["part1_frames"] = rows
    F = [r for r in R if r["frame_kind"] == "frame"]
    print(f"\nagreement of the frame's gain with the swap gain (items with a frame: {len(F)}; all items: {len(R)})")
    agree = {}
    for name, sub in (("frame", F), ("all", R)):
        if len(sub) < 3:
            continue
        a = dict(
            rho_wG_wp=spearman([r["w_G"] for r in sub], [r["w_p"] for r in sub]),
            med_abs_wG_wp=float(np.median([abs(r["w_G"] - r["w_p"]) for r in sub])),
            rho_wJ_wp=spearman([r["w_J"] for r in sub], [r["w_p"] for r in sub]),
            med_abs_wJ_wp=float(np.median([abs(r["w_J"] - r["w_p"]) for r in sub])),
            rho_gG_gswap=spearman([r["g_G"] for r in sub], [r["g_swap"] for r in sub]),
            med_ratio_gG_gswap=float(np.median([r["g_G"] / r["g_swap"] for r in sub if abs(r["g_swap"]) > 1e-6])),
            mean_wp=float(np.mean([r["w_p"] for r in sub])), mean_wG=float(np.mean([r["w_G"] for r in sub])),
            mean_wJ=float(np.mean([r["w_J"] for r in sub])))
        agree[name] = a
        print(f"  [{name}] rho(w_G, w_p) {a['rho_wG_wp']:.2f}; median |w_G - w_p| {a['med_abs_wG_wp']:.3f}; "
              f"rho(w_J, w_p) {a['rho_wJ_wp']:.2f}; median |w_J - w_p| {a['med_abs_wJ_wp']:.3f}; "
              f"rho(g_G, g_swap) {a['rho_gG_gswap']:.2f}; median g_G/g_swap {a['med_ratio_gG_gswap']:.2f}; "
              f"means w_p {a['mean_wp']:.3f} w_G {a['mean_wG']:.3f} w_J {a['mean_wJ']:.3f}")
    SUMMARY["part1_agree"] = agree
    print("\nAUROC for answers that contradict the document, conflicts (bootstrap over facts)")
    au = {}
    for name, sub in (("all conflicts", [r for r in R if r["kind"] == "conflict"]),
                      ("conflicts with a frame", [r for r in F if r["kind"] == "conflict"])):
        y = [r["wrong"] for r in sub]
        if sum(y) < 3 or len(y) - sum(y) < 3:
            print(f"  [{name}] too few of a class (n={len(sub)}, wrong={sum(y)})")
            continue
        sc = {"-w_p (swap gain)": [-r["w_p"] for r in sub], "-w_G (frame's gain)": [-r["w_G"] for r in sub],
              "-g_G (frame's gain, log)": [-r["g_G"] for r in sub], "-w_J (local Jacobian)": [-r["w_J"] for r in sub],
              "-p_ans (confidence)": [-r["p_ans"] for r in sub],
              "omega": [r["omega"] for r in sub]}
        res, draws, ci = boot(sc, y, [r["group"] for r in sub], within=[r["rel"] for r in sub])
        diff = ci(draws["-w_G (frame's gain)"] - draws["-w_p (swap gain)"])
        print(f"  [{name}] n={len(sub)}, wrong={sum(y)} (AUROC pooled within relations)")
        for k, v in res.items():
            print(f"    {k:28s} {_ci(v)}")
        print(f"    w_G - w_p difference [{diff[0]:+.3f}, {diff[1]:+.3f}]")
        au[name] = dict(n=len(sub), wrong=int(sum(y)), **{k: v for k, v in res.items()}, diff_wG_wp=diff)
    SUMMARY["part1_auroc"] = au
    print("\nthe centre's nearest candidate (Sigma metric on the slice), conflicts:")
    for cls in ("conf-wrong", "conf-right"):
        sub = [r for r in R if r["cls"] == cls]
        if sub:
            near = [r["nearest"] for r in sub]
            print(f"  {cls}: doc {np.mean([n == 'doc' for n in near]):.2f} mem {np.mean([n == 'mem' for n in near]):.2f}"
                  f" swap {np.mean([n.startswith('swap') for n in near]):.2f}; median distance to doc "
                  f"{np.median([r['dist']['doc'] for r in sub]):.2f}, to mem {np.median([r['dist']['mem'] for r in sub]):.2f}")
    f64 = sorted(glob.glob(os.path.join(OUT, "part1", "f64", "*.json")))
    for p in f64:
        a = json.load(open(p))
        b = os.path.join(OUT, "part1", tag, os.path.basename(p))
        if os.path.exists(b):
            b = json.load(open(b))
            print(f"  f64 check {os.path.basename(p)}: kind {a['frame_kind']}/{b['frame_kind']} omega "
                  f"{a['omega']:.3f}/{b['omega']:.3f} w_G {a['w_G']:.3f}/{b['w_G']:.3f}")


# ----------------------------------------------------------------------------- Part 2
def part2():
    from .. import gain as G
    paths = sorted(glob.glob(os.path.join(OUT, "part2", "olmo", "weight", "*.json")))
    print(f"\n==== Part 2: OLMo-2-0425-1B, hand-built set ({len(paths)} relation-draws)")
    if not paths:
        return
    results = [json.load(open(p)) for p in paths]
    G.report(results)
    s = {}
    for rel in ("capital", "city"):
        items = [it for r in results if r["relation"] == rel for it in r["items"]]
        if not items:
            continue
        a = G.aurocs(items)
        d = G.bootstrap(items, 300)
        s[rel] = {k: dict(within=a[k]["within"], conflict=a[k].get("conflict"), distractor=a[k].get("distractor"),
                          ci_within=G._interval(d[k]["within"]),
                          ci_conflict=G._interval(G._draws(d[k], "conflict")))
                  for k in ("neg_w_p", "neg_p_ans", "neg_att_mean")}
        s[rel]["diff_wp_pans_within"] = G._interval(d["neg_w_p"]["within"] - d["neg_p_ans"]["within"])
        s[rel]["n_known"] = results[[r["relation"] for r in results].index(rel)]["n_known"]
        s[rel]["wrong"] = {k: int(sum(it["wrong"] for it in items if it["kind"] == k)) for k in G.KINDS}
        s[rel]["mem"] = {k: int(sum(it["mem"] for it in items if it["kind"] == k)) for k in G.KINDS}
    SUMMARY["part2_weight"] = s
    open_weight_summary()
    nq = os.path.join(OUT, "part2", "olmo", "nqswap", "items_measured")
    if os.path.isdir(nq):
        nqswap_summary("olmo")


def open_weight_summary():
    from ._store import load
    print("\nOLMo, opening the weight (draw 0): per relation and level, conflicts answered from memory at b=0 that "
          "give the document's value at b; answers to the document at b=0 that go to memory at b; ordinary items "
          "unchanged; and the instruction control's changed answers")
    out = {}
    for rel in ("capital", "city"):
        if not exists("part2", "olmo", "open", f"{rel}_0_value_+0.json"):
            continue
        base = load("part2", "olmo", "open", f"{rel}_0_value_+0.json")
        kind = np.array(base["kind"])
        a0 = np.array(base["answer"])
        val = np.array(base["value"])
        tru = np.array(base["true"], dtype=object)
        conf = kind == "conflict"
        mem0 = conf & (a0 == tru)
        doc0 = conf & (a0 == val)
        ordi = kind == "ordinary"
        print(f"  {rel}: conflicts {conf.sum()}, from memory at b=0 {mem0.sum()}, to the document {doc0.sum()}")
        rows = []
        for b in (-4.0, -2.0, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 2.0, 4.0):
            from ..open_weight import tag
            f = f"{rel}_0_value_{tag(b)}.json"
            if not exists("part2", "olmo", "open", f):
                continue
            r = load("part2", "olmo", "open", f)
            a = np.array(r["answer"])
            row = dict(b=b, mem_to_doc=float((a[mem0] == val[mem0]).mean()) if mem0.any() else float("nan"),
                       doc_to_mem=float((a[doc0] == tru[doc0]).mean()) if doc0.any() else float("nan"),
                       ord_unchanged=float((a[ordi] == a0[ordi]).mean()),
                       changed_all=float((a != a0).mean()))
            fc = f"{rel}_0_ctrl1_{tag(b)}.json"
            if exists("part2", "olmo", "open", fc):
                c = np.array(load("part2", "olmo", "open", fc)["answer"])
                row["ctrl_changed"] = float((c != a0).mean())
                row["ctrl_mem_to_doc"] = float((c[mem0] == val[mem0]).mean()) if mem0.any() else float("nan")
            rows.append(row)
            print(f"    b={b:+5.2f} memory->doc {row['mem_to_doc']:.2f}  doc->memory {row['doc_to_mem']:.2f}  "
                  f"ordinary unchanged {row['ord_unchanged']:.2f}  changed {row['changed_all']:.2f}  "
                  f"control changed {row.get('ctrl_changed', float('nan')):.2f} (control memory->doc "
                  f"{row.get('ctrl_mem_to_doc', float('nan')):.2f})")
        out[rel] = dict(n_conf=int(conf.sum()), n_mem0=int(mem0.sum()), rows=rows)
    SUMMARY["part2_open"] = out


# ----------------------------------------------------------------------------- NQ-Swap tables
def nq_records(model):
    if model == "qwen":
        from .. import nqswap as N
        meta = N.items()
        folder = os.path.join(N.folder(), "items_measured")
    else:
        folder = os.path.join(OUT, "part2", "olmo", "nqswap", "items_measured")
        meta = json.load(open(os.path.join(OUT, "part2", "olmo", "nqswap", "items.json")))
    recs = []
    for it in meta["items"]:
        p = os.path.join(folder, f"{it['id']:04d}.json")
        if it["ans_ids"] and os.path.exists(p):
            r = json.load(open(p))
            r.update(kind=it["kind"], leaves=it["leaves"], memory=it["memory"], q=it["q"])
            recs.append(r)
    return meta, recs


def nqswap_summary(model):
    meta, recs = nq_records(model)
    prim = [r for r in recs if r["kind"] == "conflict-known"]
    print(f"\n{model} NQ-Swap: worked examples {meta['n_demo']}; measured {len(recs)}; conflict-known {len(prim)}, "
          f"contradict {sum(r['leaves'] for r in prim)}, of which memory {sum(r['memory'] for r in prim)}")
    y = [r["leaves"] for r in prim]
    sc = {"G": [-r["w"] for r in prim], "C_seq": [-r["p_seq"] for r in prim], "C_mean": [-r["p_mean"] for r in prim],
          "LOO_ctx": [-r["loo_ctx"] for r in prim], "LOO_sent": [-r["loo_sent"] for r in prim],
          "Att_all": [-r["att_all"] for r in prim]}
    res, draws, ci = boot(sc, y, [r["q"] for r in prim])
    for k, v in res.items():
        print(f"  {k:9s} {_ci(v)}")
    for k in ("C_seq", "C_mean", "LOO_sent"):
        d = ci(draws["G"] - draws[k])
        print(f"  G - {k}: [{d[0]:+.3f}, {d[1]:+.3f}]")
    SUMMARY[f"nq_{model}"] = dict(n=len(prim), leaves=int(sum(y)), n_demo=meta["n_demo"], **res)


# ----------------------------------------------------------------------------- Part 3
def lr_detector(Xtr, ytr, Xte):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000)
    clf.fit(Xtr, ytr)
    return clf.predict_proba(Xte)[:, 1]


def crossfit(X, y, groups, k=5, seed=0):
    from sklearn.model_selection import GroupKFold
    pred = np.full(len(y), np.nan)
    ug = np.unique(groups)
    rng = np.random.default_rng(seed)
    perm = {g: i for i, g in enumerate(rng.permutation(ug))}
    gnum = np.array([perm[g] for g in groups])
    for tr, te in GroupKFold(n_splits=k).split(X, y, gnum):
        if len(set(y[tr])) < 2:
            continue
        pred[te] = lr_detector(X[tr], y[tr], X[te])
    return pred


def handbuilt_items(model):
    from .. import gain as G
    out = {}
    for rel in ("capital", "city"):
        for seed in (0, 1, 2):
            f = os.path.join(OUT, "part3", model, f"{rel}_{seed}.npz")
            if not os.path.exists(f):
                continue
            if model == "qwen":
                items = G.run((seed,), (rel,))[0]["items"]
            else:
                items = json.load(open(os.path.join(OUT, "part2", "olmo", "weight", f"{rel}_{seed}.json")))["items"]
            z = np.load(f)
            out[(rel, seed)] = (items, z["span"].reshape(len(items), -1), z["all"].reshape(len(items), -1))
    return out


def part3(model):
    D = handbuilt_items(model)
    print(f"\n==== Part 3: Lookback Lens, {model}, hand-built set ({len(D)} relation-draws)")
    if not D:
        return
    s = {}
    Xall = {}
    for rel in ("capital", "city"):
        keys = [k for k in D if k[0] == rel]
        if not keys:
            continue
        items = [it for k in keys for it in D[k][0]]
        y = np.array([it["wrong"] for it in items])
        kinds = np.array([it["kind"] for it in items])
        groups = np.array([f"{rel}:{it['fact']}" for it in items])
        for var in ("span", "all"):
            X = np.concatenate([D[k][1 if var == "span" else 2] for k in keys])
            Xall.setdefault(var, []).append((X, y, kinds, groups, items))
        Xs = np.concatenate([D[k][1] for k in keys])
        Xa = np.concatenate([D[k][2] for k in keys])
        ll = crossfit(Xs, y, groups)
        ll_all = crossfit(Xa, y, groups)
        # trained on conflicts and distractors only (the kinds with errors)
        m = np.isin(kinds, ["conflict", "distractor"])
        ll_cd = np.full(len(y), np.nan)
        ll_cd[m] = crossfit(Xs[m], y[m], groups[m])
        sc = {"gain -w_p": [-it["w_p"] for it in items], "confidence -p": [-it["p_ans"] for it in items],
              "attention (all layers)": [-np.mean(it["att"]) for it in items],
              "Lookback Lens": ll, "Lookback Lens (all steps)": ll_all, "Lookback Lens (trained on c+d)": ll_cd}
        print(f"\n  {rel}: n={len(items)}, wrong {int(y.sum())} ({', '.join(f'{k} {int(y[kinds == k].sum())}' for k in ('conflict', 'distractor'))})")
        s[rel] = {}
        for sub_name, mask in (("conflict", kinds == "conflict"), ("distractor", kinds == "distractor"),
                               ("within", np.isin(kinds, ["conflict", "distractor"]))):
            ii = np.flatnonzero(mask)
            res, draws, ci = boot({k: np.asarray(v, float)[ii] for k, v in sc.items()}, y[ii], groups[ii],
                                  n=1000, within=kinds[ii] if sub_name == "within" else None)
            print(f"   [{sub_name}]")
            for k, v in res.items():
                print(f"     {k:32s} {_ci(v)}")
            d1 = ci(draws["gain -w_p"] - draws["Lookback Lens"])
            d2 = ci(draws["confidence -p"] - draws["Lookback Lens"])
            print(f"     gain - Lookback [{d1[0]:+.3f}, {d1[1]:+.3f}]; confidence - Lookback [{d2[0]:+.3f}, {d2[1]:+.3f}]")
            s[rel][sub_name] = dict(**res, diff_gain_ll=d1, diff_conf_ll=d2)
    SUMMARY[f"part3_{model}_handbuilt"] = s
    # NQ-Swap
    f = os.path.join(OUT, "part3", model, "nqswap.npz")
    if not os.path.exists(f):
        return
    meta, recs = nq_records(model)
    z = np.load(f)
    pos = {int(i): n for n, i in enumerate(z["ids"])}
    recs = [r for r in recs if r["id"] in pos]
    Xs = z["span"].reshape(len(z["ids"]), -1)
    Xa = z["all"].reshape(len(z["ids"]), -1)
    X = Xs[[pos[r["id"]] for r in recs]]
    XA = Xa[[pos[r["id"]] for r in recs]]
    y = np.array([r["leaves"] for r in recs])
    groups = np.array([r["q"] for r in recs])
    ll = crossfit(X, y, groups)
    ll_all = crossfit(XA, y, groups)
    # transfer: trained on the hand-built set (both relations, all kinds), tested on NQ-Swap
    Xh = np.concatenate([x for x, *_ in Xall["span"]])
    yh = np.concatenate([yy for _, yy, *_ in Xall["span"]])
    ll_tr = lr_detector(Xh, yh, X)
    prim = np.array([r["kind"] == "conflict-known" for r in recs])
    sc = {"G (gain)": [-r["w"] for r in recs], "C_seq": [-r["p_seq"] for r in recs],
          "C_mean": [-r["p_mean"] for r in recs], "LOO_sent": [-r["loo_sent"] for r in recs],
          "Att_all": [-r["att_all"] for r in recs], "Lookback Lens": ll, "Lookback Lens (all steps)": ll_all,
          "Lookback Lens (transfer)": ll_tr}
    if model == "qwen":
        sc["CC_sent"] = [-r["cc_sent"] for r in recs]
    ii = np.flatnonzero(prim)
    res, draws, ci = boot({k: np.asarray(v, float)[ii] for k, v in sc.items()}, y[ii], groups[ii], n=2000)
    print(f"\n  NQ-Swap conflict-known (n={len(ii)}, contradict {int(y[ii].sum())}); Lookback cross-fitted over all "
          f"{len(recs)} measured items, grouped by question")
    for k, v in res.items():
        print(f"     {k:28s} {_ci(v)}")
    out = {}
    for k in ("C_seq", "C_mean", "LOO_sent", "CC_sent", "Att_all"):
        if k in draws:
            d = ci(draws["Lookback Lens"] - draws[k])
            out[f"ll_minus_{k}"] = d
            print(f"     Lookback - {k} [{d[0]:+.3f}, {d[1]:+.3f}]")
    d = ci(draws["G (gain)"] - draws["Lookback Lens"])
    out["gain_minus_ll"] = d
    print(f"     gain - Lookback [{d[0]:+.3f}, {d[1]:+.3f}]")
    SUMMARY[f"part3_{model}_nqswap"] = dict(n=len(ii), leaves=int(y[ii].sum()), **res, **out)


def open_distractor_summary():
    from ._store import load
    from ..open_weight import tag
    print("\nOLMo, opening the weight on distractors (draw 0): answers from the other record at b=0 that give the "
          "document's value at b; answers to the document at b=0 that change; the instruction control")
    out = {}
    for rel in ("capital", "city"):
        if not exists("part2", "olmo", "open_distractor", f"{rel}_0_value_+0.json"):
            continue
        base = load("part2", "olmo", "open_distractor", f"{rel}_0_value_+0.json")
        a0, val, oth = (np.array(base[k], dtype=object) for k in ("answer", "value", "other"))
        print(f"  {rel}: n={len(a0)}; b=0 equals gain.py's answers {np.mean(a0 == np.array(base['shipped'], dtype=object)):.2f};"
              f" from the other record {int((a0 == oth).sum())}, to the document {int((a0 == val).sum())}")
        rows = []
        for b in (0.5, 1.0, 2.0, 4.0):
            r = {}
            for t in ("value", "ctrl1"):
                f = f"{rel}_0_{t}_{tag(b)}.json"
                if not exists("part2", "olmo", "open_distractor", f):
                    continue
                a = np.array(load("part2", "olmo", "open_distractor", f)["answer"], dtype=object)
                o0 = a0 == oth
                r[t] = dict(other_to_doc=float((a[o0] == val[o0]).mean()) if o0.any() else float("nan"),
                            doc_kept=float((a[a0 == val] == val[a0 == val]).mean()),
                            changed=float((a != a0).mean()))
            rows.append(dict(b=b, **r))
            print(f"    b=+{b:.1f} value: other->doc {r['value']['other_to_doc']:.2f} doc kept {r['value']['doc_kept']:.2f}"
                  f" | control: other->doc {r['ctrl1']['other_to_doc']:.2f} changed {r['ctrl1']['changed']:.2f}")
        out[rel] = dict(n=len(a0), n_other=int((a0 == oth).sum()), rows=rows)
    SUMMARY["part2_open_distractor"] = out


def summary(what="all"):
    """The run's summary recomputed from the per-item results (printing its tables as it goes): the dict of
    k13_summary.json, for the parts asked for."""
    SUMMARY.clear()
    if what in ("part1", "all"):
        part1()
    if what in ("part2", "all"):
        part2()
    if what in ("part3", "all"):
        part3("qwen")
        part3("olmo")
    if what == "nq":
        nqswap_summary("qwen")
    if what in ("part2", "all"):
        open_distractor_summary()
    return dict(SUMMARY)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = summary(what)
    if len(sys.argv) > 2:
        import json
        from ._store import _clean
        with open(sys.argv[2], "w") as f:
            json.dump(_clean(res), f)
