"""The run-time settings every measurement assumes: one thread, float64, and a named seed per draw.

configure() sets the threads and the default dtype; gen(seed) returns a seeded torch generator;
strict_cache() says whether a cache miss should raise.
"""

import os

THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


def configure(threads=1, float64=True):
    """Use `threads` threads in torch and the numerical libraries, and float64 by default.

    Call it first, in a notebook and in every worker process. The cached results were computed on
    one thread: more threads change the order of reductions, and so the last bits of every number.
    The environment variables reach worker processes spawned later; JAX reads its flags when it
    starts.
    """
    for name in THREAD_VARIABLES:
        os.environ[name] = str(threads)
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    xla_threads = f"intra_op_parallelism_threads={threads}"
    os.environ.setdefault("XLA_FLAGS", f"--xla_cpu_multi_thread_eigen=false {xla_threads}")
    import torch

    torch.set_num_threads(threads)
    if float64:
        torch.set_default_dtype(torch.float64)


def gen(seed):
    """A torch random generator seeded with `seed`."""
    import torch

    return torch.Generator().manual_seed(int(seed))


def strict_cache():
    """True if JACFRAME_STRICT_CACHE=1: a cache miss raises instead of training or computing."""
    return os.environ.get("JACFRAME_STRICT_CACHE") == "1"
