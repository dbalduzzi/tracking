"""The run settings: the paper's (the full mode) or a smoke test, the worker processes and the cache.

Read once from the environment when the package is imported (the notebook sets them first):
  TRACKING_FAST=1        a smoke test: one seed, short training, few test sequences. It runs the small
                         networks end to end in minutes; its numbers mean nothing.
  TRACKING_CACHE         the folder of cached results and trained networks (default: cache/ in the
                         working directory); each mode has its own subfolder, full/ or fast/.
  TRACKING_PRETRAINED=1  compute the results on pretrained models (Pythia, Qwen2.5-0.5B) that are not
                         cached; this downloads the models from the Hugging Face hub and takes hours.
                         Off (the default), those sections report the cached results, or say that
                         there are none.
  TRACKING_PROCS         the most worker processes run at once (default 6).
  JACFRAME_STRICT_CACHE=1  a missing result or network raises instead of being computed.

Every run is a top-level function of its arguments that returns a small dict; `run_tasks` runs a list
of them in worker processes and caches each result as JSON, so a rerun loads it. To recompute
everything, point TRACKING_CACHE at an empty folder.
"""

import contextlib
import os

import numpy as np

from jacframe import cache as jacframe_cache
from jacframe import runtime

FAST = os.environ.get("TRACKING_FAST", "0") == "1"
MODE = "fast" if FAST else "full"
CACHE = os.path.abspath(os.path.join(os.environ.get("TRACKING_CACHE", "cache"), MODE))
PRETRAINED = os.environ.get("TRACKING_PRETRAINED", "0") == "1"
PROCS = int(os.environ.get("TRACKING_PROCS", "6"))


def by_mode(full, fast):
    """A setting: its value in the full mode, or in the fast mode."""
    return fast if FAST else full


def configure(threads=1):
    """One thread and float32 by default (the networks are trained in float32); called first in the
    notebook and in every worker. Measurements that need float64 convert explicitly."""
    runtime.configure(threads=threads, float64=False)


@contextlib.contextmanager
def default_dtype(dtype):
    """Torch's default dtype set inside the block, restored after it."""
    import torch

    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def path(*parts):
    """A path inside the cache of the current mode, its folders made."""
    return jacframe_cache.cache_path(CACHE, *parts)


def run_tasks(fn, arglist, name, procs=None):
    """fn(*args) for every args in arglist, cached at CACHE/<name>/<args joined by _>.json.

    The calls not yet cached run in at most `procs` (default PROCS) spawned workers, each configured
    first. The file name depends on the arguments' text: 2.0 and 2 are different keys.
    """
    procs = PROCS if procs is None else procs
    return jacframe_cache.run_tasks(fn, arglist, name, root=CACHE, procs=procs, initializer=configure)


def cached(name, *args):
    """True if the result of name(*args) is in the cache."""
    return os.path.exists(os.path.join(CACHE, name, "_".join(str(a) for a in args) + ".json"))


def load(name, *args):
    """A cached result, read without computing it: CACHE/<name>/<args joined by _>.json."""
    return jacframe_cache.load_json(path(name, "_".join(str(a) for a in args) + ".json"))


def round_floats(d, nd=6):
    """The floats of a nested result rounded to nd decimals, to keep the cached JSON small."""
    if isinstance(d, dict):
        return {k: round_floats(v, nd) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [round_floats(v, nd) for v in d]
    if isinstance(d, (float, np.floating)):
        return float(round(float(d), nd)) if np.isfinite(d) else float(d)
    return d
