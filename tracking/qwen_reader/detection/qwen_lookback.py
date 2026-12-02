"""k13 Part 3 on Qwen2.5-0.5B: Lookback Lens features for the hand-built set (gain.py's items, draws 0-2, both
relations) and NQ-Swap (nqswap.py's items). Saved as runs/part3/qwen/ (_store.OUT): <rel>_<seed>.npz and nqswap.npz."""

import os
os.environ.setdefault("TRACKING_NQSWAP_THREADS", "1")
import numpy as np

from ._store import out, exists  # noqa: E402
from .. import gain as G  # noqa: E402
from .. import nqswap as N  # noqa: E402
from . import lookback as LB  # noqa: E402

G.THREADS = 1
N.THREADS = 1


def main():
    for rel in G.RELATIONS:
        for seed in G.SEEDS:
            name = f"{rel}_{seed}.npz"
            if exists("part3", "qwen", name):
                continue
            measured = G.run((seed,), (rel,))[0]
            span, allst = LB.handbuilt(G, rel, seed, measured)
            np.savez(out("part3", "qwen", name), span=span, all=allst)
            print(name, span.shape, flush=True)
    if not exists("part3", "qwen", "nqswap.npz"):
        d = N.items()
        items = [it for it in d["items"] if it["ans_ids"]]
        span, allst = LB.nqswap(N, items, d["n_demo"])
        np.savez(out("part3", "qwen", "nqswap.npz"), span=span, all=allst, ids=np.array([it["id"] for it in items]))
        print("nqswap", span.shape, flush=True)


if __name__ == "__main__":
    main()
