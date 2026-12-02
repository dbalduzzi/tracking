"""Where the run's per-item results live: CACHE/pretrained/reader_k13/runs (TRACKING_CACHE/full/...)."""

import json
import os

import numpy as np

from ... import settings

OUT = os.path.join(settings.CACHE, "pretrained", "reader_k13", "runs")


def out(*parts):
    """A path in the runs folder, its folders made."""
    p = os.path.join(OUT, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def save(obj, *parts):
    p = out(*parts)
    with open(p + ".tmp", "w") as f:
        json.dump(_clean(obj), f)
    os.replace(p + ".tmp", p)
    return p


def load(*parts):
    with open(os.path.join(OUT, *parts)) as f:
        return json.load(f)


def exists(*parts):
    return os.path.exists(os.path.join(OUT, *parts))
