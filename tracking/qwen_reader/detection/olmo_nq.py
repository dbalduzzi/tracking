"""k13 Part 2 on NQ-Swap with OLMo-2-0425-1B: nqswap.py's construction (closed-book screen, pilot, items) and its
per-item measurement, with the model swapped and, for CPU, conflict-known items only (at most 200) and no
ContextCite ablations (N_ABL = 0; its columns are then empty). Everything is written under
runs/part2/olmo/nqswap/ (_store.OUT); NQ-Swap's dev split is downloaded into the HF cache."""

import os

os.environ.setdefault("TRACKING_NQSWAP_THREADS", "1")
import numpy as np

from ._store import out, exists  # noqa: E402
from .. import nqswap as N  # noqa: E402
from . import lookback as LB  # noqa: E402

N.MODEL = "allenai/OLMo-2-0425-1B"
N.THREADS = 1
N.N_KNOWN, N.N_UNKNOWN, N.N_ORD = 200, 0, 0
N.N_ABL = 0
FOLDER = os.path.dirname(out("part2", "olmo", "nqswap", "x"))


def _data_file():
    from huggingface_hub import hf_hub_download
    return hf_hub_download(N.DATASET, "data/dev-00000-of-00001.parquet", repo_type="dataset")


N.folder = lambda: FOLDER
N.data_file = _data_file


def nqbuild():
    if not os.path.exists(os.path.join(FOLDER, "items.json")):
        N.build_items()
    d = N.items()
    print("n_demo", d["n_demo"], "items", len(d["items"]), flush=True)


def nqmeasure():
    nqbuild()
    N.measure_missing()
    if not exists("part3", "olmo", "nqswap.npz"):
        d = N.items()
        items = [it for it in d["items"] if it["ans_ids"]]
        span, allst = LB.nqswap(N, items, d["n_demo"])
        np.savez(out("part3", "olmo", "nqswap.npz"), span=span, all=allst, ids=np.array([it["id"] for it in items]))
        print("lookback nqswap", span.shape, flush=True)
