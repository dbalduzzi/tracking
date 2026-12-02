"""Results cached as JSON, one file per call, computed in spawned worker processes where missing.

A run is a top-level function of an importable module that returns a small dict. `run_tasks` caches
each call's result at root/<name>/<args joined by _>.json, so a rerun loads it instead of computing
it, and returns the results in order. The file name depends on `name` and on the arguments' text:
2.0 and 2 are different keys. save_json, load_json and cache_path are the file helpers.
"""

import json
import os
import time

import numpy as np

from .runtime import strict_cache


def clean(o):
    """o made JSON-serialisable: numpy scalars and arrays as Python numbers and lists, nan kept."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if hasattr(o, "item") and callable(o.item) and getattr(o, "ndim", 1) == 0:
        return o.item()
    return o


def save_json(path, obj):
    """Write obj as JSON to path, through a temporary file; returns path."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(clean(obj), f)
    os.replace(path + ".tmp", path)
    return path


def load_json(path):
    """The JSON object at path."""
    with open(path) as f:
        return json.load(f)


def cache_path(root, *parts):
    """A path inside the cache root, its folders made."""
    p = os.path.join(root, *parts)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def _run_and_save(fn, args, path):
    """Worker: run fn(*args), save the result at path, return (path, seconds)."""
    t0 = time.time()
    save_json(path, fn(*args))
    return path, time.time() - t0


def run_tasks(fn, arglist, name, *, root, procs=6, initializer=None):
    """fn(*args) for every args in arglist, each cached at root/<name>/<args joined by _>.json.

    The calls not yet cached run in at most `procs` spawned worker processes, each of which first
    calls initializer() if one is given (e.g. runtime.configure). Returns the results in the order
    of arglist. With JACFRAME_STRICT_CACHE=1 a missing result raises instead. Called from a script,
    it needs the usual `if __name__ == '__main__'` guard.
    """
    import concurrent.futures as cf
    import multiprocessing as mp

    paths = [
        cache_path(root, name, ("_".join(str(a) for a in args) or "result") + ".json")
        for args in arglist
    ]
    todo = [(a, p) for a, p in zip(arglist, paths) if not os.path.exists(p)]
    if todo and strict_cache():
        raise FileNotFoundError(f"strict cache: {len(todo)} results of {name} are missing")
    if todo:
        if procs <= 1 or len(todo) == 1:
            for a, p in todo:
                _run_and_save(fn, a, p)
        else:
            context = mp.get_context("spawn")
            with cf.ProcessPoolExecutor(
                max_workers=min(procs, len(todo)), mp_context=context, initializer=initializer
            ) as ex:
                for fut in [ex.submit(_run_and_save, fn, a, p) for a, p in todo]:
                    fut.result()
    return [load_json(p) for p in paths]
